"""GP4 Task 5: the numbers behind the report, from one run's bag.

    cd ads_pipeline
    python3 -m tools.gp4_analysis --bag $HOME/gp4_data/run_ekf --pose ekf \
        --name ekf --out-dir ../results/gp4
    python3 -m tools.gp4_analysis --bag $HOME/gp4_data/run_truth --pose truth \
        --name truth --out-dir ../results/gp4

--pose says which pose the planner and behavior nodes used in the run:
ekf (/localization/pose, the default launch) or truth (/ground_truth/ego).
The run is cut where tools/evaluate_run.py stops scoring it: the first
moment the car is within 2.0 m of the goal.

Writes:
- analysis_<name>.json: time in each behavior state, time stopped, the
  EKF's position error against the truth, the cross-track error and where
  its maximum is, and the two re-planning triggers computed again from the
  recorded tracks and pose;
- episodes_<name>.txt: every stretch the behavior node was not in
  LANE_FOLLOW, with what each node published when it began;
- timeline_<name>.csv: one row per behavior message (one per tick).

The behavior node's decision is recomputed from the recorded tracks, light
and pose with the package's own functions. The LiDAR stop check cannot be
recomputed (the bag has no LiDAR), so an EMERGENCY_STOP that the tracks
do not explain is put down to it.
"""
import argparse
import bisect
import csv
import json
import math
import os

import numpy as np
import yaml

from ads_pipeline.behavior_core import BehaviorTree, ahead_by_class, stop_line_speed
from ads_pipeline.behavior_node import goal_reached
from ads_pipeline.bicycle_sim import cross_track
from ads_pipeline.planner_core import obstacle_on_path, off_path
from ads_pipeline.planner_node import away_from_lights, path_ahead
from tools import bag_io
from tools.evaluate_run import arrival_index, lights_on_sim_clock, read_light_records

TOPICS = ['/ground_truth/ego', '/ground_truth/objects', '/planning/path',
          '/behavior/state', '/behavior/target_speed', '/control/vehicle_cmd',
          '/localization/pose', '/perception/tracks']


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def latest(stamps, t):
    """Index of the last stamp at or before t; -1 if none."""
    return bisect.bisect_right(stamps, t + 1e-6) - 1


def params(path, node):
    return yaml.safe_load(open(path))[node]['ros__parameters']


def along_path(path, xy, band):
    """(meters along the path to the waypoint nearest xy, distance to the
    path) when xy lies within band of the path; None otherwise."""
    if len(path) < 2:
        return None
    d = cross_track(path, xy[0], xy[1])
    if d > band:
        return None
    k = int(np.argmin(np.hypot(path[:, 0] - xy[0], path[:, 1] - xy[1])))
    s = float(np.hypot(*np.diff(path[:k + 1], axis=0).T).sum()) if k else 0.0
    return s, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--pose', choices=['ekf', 'truth'], required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out-dir', default='../results/gp4')
    ap.add_argument('--config-dir', default='config')
    ap.add_argument('--points-file', default='routes/town01_points.json')
    a = ap.parse_args()

    bp = params(os.path.join(a.config_dir, 'behavior_config.yaml'), 'behavior_node')
    pp = params(os.path.join(a.config_dir, 'planner_config.yaml'), 'planner_node')
    tree = BehaviorTree(bp.get('target_speed', 8.0), bp.get('slow_speed', 3.0),
                        bp.get('emergency_distance', 8.0), bp.get('obstacle_distance', 15.0),
                        bp.get('stop_distance', 20.0), bp.get('creep_speed', 2.0))
    look, ped_look = bp.get('lookahead_s', 2.0), bp.get('ped_lookahead_s', 1.0)
    band, target = bp.get('clearance', 2.0), bp.get('target_speed', 8.0)
    stop_brake, stop_margin = bp.get('stop_brake', 2.0), bp.get('stop_margin', 1.0)
    clearance, max_dev = pp.get('obstacle_clearance', 3.0), pp.get('max_deviation', 2.0)
    static_speed, queue_m = pp.get('static_speed', 0.5), pp.get('queue_m', 30.0)
    settle_s = params(os.path.join(a.config_dir, 'controller_config.yaml'),
                      'controller_node').get('settle_s', 4.0)
    pts = json.load(open(a.points_file))
    stops = np.array([s for l in pts['lights'] for s in l['stop_xy']])

    d = bag_io.read(a.bag, TOPICS)
    ego = d['/ground_truth/ego']
    te = [t for t, _ in ego]
    exy = np.array([[m.pose.pose.position.x, m.pose.pose.position.y] for _, m in ego])
    eyaw = [yaw_of(m.pose.pose.orientation) for _, m in ego]
    ev = np.array([math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y) for _, m in ego])

    paths = [(t, np.array([[q.pose.position.x, q.pose.position.y] for q in m.poses]))
             for t, m in d['/planning/path']]
    tp = [t for t, _ in paths]
    route = paths[0][1]
    k_arr = arrival_index(route, exy)
    t0, t_end = te[0], te[k_arr]

    ekf = d['/localization/pose']
    tk = [t for t, _ in ekf]
    kxy = np.array([[m.pose.position.x, m.pose.position.y] for _, m in ekf])
    kyaw = [yaw_of(m.pose.orientation) for _, m in ekf]

    tracks = {round(t, 3): m for t, m in d['/perception/tracks']}
    cmds = {round(t, 3): m for t, m in d['/control/vehicle_cmd']}
    lights = {round(t, 3): (s, dist) for t, s, dist, _ in
              lights_on_sim_clock(read_light_records(a.bag))}
    objs = {round(t, 3): m for t, m in d['/ground_truth/objects']}
    states = [m.data for _, m in d['/behavior/state']]
    speeds = d['/behavior/target_speed']

    rows, prev_obj = [], {}
    for i, (t, sp) in enumerate(speeds[:len(states)]):
        if t > t_end + 1e-6:
            break
        j = latest(te, t)
        if j < 0:
            continue
        x, y, yaw, v = exy[j, 0], exy[j, 1], eyaw[j], ev[j]
        if a.pose == 'truth':
            car = (x, y, yaw)
        else:
            q = latest(tk, t)
            car = (kxy[q, 0], kxy[q, 1], kyaw[q]) if q >= 0 else None
        q = latest(tk, t)
        ekf_err = (float(math.hypot(kxy[q, 0] - x, kxy[q, 1] - y))
                   if q >= 0 and abs(tk[q] - t) < 1e-3 else math.nan)
        ip = latest(tp, t)
        path = paths[ip][1] if ip >= 0 else np.zeros((0, 2))
        path_seen = ip >= 0
        cut = path
        if len(path) and car is not None:
            cut = path[int(np.argmin(np.hypot(path[:, 0] - car[0], path[:, 1] - car[1]))):]

        # The behavior node's decision, recomputed (no LiDAR).
        msg = tracks.get(round(t, 3))
        trk = ([{'xy': (o.position.x, o.position.y), 'v': (o.velocity.x, o.velocity.y),
                 'cls': o.class_id, 'id': o.id} for o in msg.objects] if msg else [])
        light_state, light_dist = lights.get(round(t, 3), ('Unknown', math.nan))
        ahead = ahead_by_class(cut, trk, look, ped_look, band)
        st, spd = tree.tick(ahead, light_state, light_dist, len(path) == 0, path_seen)
        rec = st.name
        if rec == 'STOP' and light_state in ('Red', 'Yellow'):
            spd = stop_line_speed(light_dist, target, stop_brake, stop_margin)
        if path_seen and goal_reached(cut):
            rec, spd = 'STOP', 0.0
        # The same, with other prediction horizons (tuning of lookahead_s).
        variants = {f'ahead_v{lv:g}_p{lp:g}': ahead_by_class(cut, trk, lv, lp, band)
                    for lv, lp in ((1.0, 1.0), (3.0, 1.0), (2.0, 2.0))}
        near_trk = (math.inf, None)
        for o in trk:
            s_o = ahead_by_class(cut, [o], look, ped_look, band)
            if s_o < near_trk[0]:
                near_trk = (s_o, o)

        # The nearest real object on the path ahead of the true car (2 m band).
        true_cut = path[int(np.argmin(np.hypot(path[:, 0] - x, path[:, 1] - y))):] \
            if len(path) else path
        near_gt, gm = (math.inf, None, math.nan, math.nan), objs.get(round(t, 3))
        cur_obj = {}
        if gm is not None:
            for o in gm.detections:
                ox, oy = o.bbox.center.position.x, o.bbox.center.position.y
                cur_obj[o.id] = (ox, oy)
                if math.hypot(ox - x, oy - y) < 1.5 or math.hypot(ox - x, oy - y) > 60.0:
                    continue
                hit = along_path(true_cut, (ox, oy), band)
                if hit and hit[0] < near_gt[0]:
                    pv = prev_obj.get(o.id)
                    ov = math.hypot(ox - pv[0], oy - pv[1]) / 0.05 if pv else math.nan
                    cls = o.results[0].hypothesis.class_id if o.results else '?'
                    near_gt = (hit[0], cls, hit[1], ov)
        prev_obj = cur_obj

        # The planner's two triggers, recomputed with the pose it used.
        pose_xy = car[:2] if car is not None else None
        dev = (float(np.min(np.hypot(path[:, 0] - pose_xy[0], path[:, 1] - pose_xy[1])))
               if len(path) and pose_xy is not None else math.nan)
        trig2 = bool(pose_xy is not None and len(path) and off_path(path, pose_xy, max_dev))
        standing = [(o['xy'][0], o['xy'][1]) for o in trk if o['cls'] == 'vehicle'
                    and math.hypot(*o['v']) < static_speed]
        standing = away_from_lights(standing, stops, queue_m)
        trig1 = bool(pose_xy is not None and len(path) and any(
            obstacle_on_path(path_ahead(path, pose_xy), [o], clearance) for o in standing))

        c = cmds.get(round(t, 3))
        o = near_trk[1]
        rows.append({
            't': round(t - t0, 3), 'x': x, 'y': y, 'v': v,
            'pose_x': car[0] if car else math.nan, 'pose_y': car[1] if car else math.nan,
            'ekf_err': ekf_err, 'cte': cross_track(route, x, y), 'pose_dev': dev,
            'state': states[i], 'target': sp.twist.linear.x, 'recomputed': rec,
            'throttle': c.throttle if c else math.nan, 'steer': c.steer if c else math.nan,
            'brake': c.brake if c else math.nan,
            'light': light_state, 'light_dist': light_dist,
            'trk_dist': near_trk[0], 'trk_id': o['id'] if o else '',
            'trk_cls': o['cls'] if o else '',
            'trk_speed': math.hypot(*o['v']) if o else math.nan,
            'gt_dist': near_gt[0], 'gt_cls': near_gt[1] or '', 'gt_off_path': near_gt[2],
            'gt_speed': near_gt[3], 'trig1': int(trig1), 'trig2': int(trig2),
            'path_seen': int(path_seen), 'ahead_v2_p1': ahead, **variants})

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, f'timeline_{a.name}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})

    dt = np.diff([r['t'] for r in rows] + [rows[-1]['t']])
    names = sorted({r['state'] for r in rows})
    state_time = {n: float(sum(dt[i] for i, r in enumerate(rows) if r['state'] == n))
                  for n in names}
    episodes, start = [], 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i]['state'] != rows[start]['state']:
            episodes.append((start, i - 1))
            start = i
    eps = [(s, e) for s, e in episodes if rows[s]['state'] != 'LANE_FOLLOW']
    moving = [r for r in rows if r['path_seen']]
    err = np.array([r['ekf_err'] for r in rows if not math.isnan(r['ekf_err'])])
    cte = np.array([r['cte'] for r in moving])
    k_cte = int(np.argmax(cte))
    rmax = moving[k_cte]
    dev_rows = [r for r in moving if not math.isnan(r['pose_dev'])]
    devs = np.array([r['pose_dev'] for r in dev_rows])
    r_dev = dev_rows[int(np.argmax(devs))]
    pose_cte = np.array([cross_track(route, r['pose_x'], r['pose_y']) for r in dev_rows])
    drive = [r for r in moving if r['v'] > 0.5]
    mism = {}
    for r in rows:
        if r['state'] != r['recomputed']:
            key = f"{r['state']} (recomputed {r['recomputed']})"
            mism[key] = mism.get(key, 0) + 1
    first_path = next(r['t'] for r in rows if r['path_seen'])
    out = {
        'run': a.name, 'pose_used': a.pose, 'bag': os.path.basename(os.path.normpath(a.bag)),
        'arrived_after_s': rows[-1]['t'],
        'first_path_after_s': first_path,
        'paths_published': len(paths),
        'state_time_s': state_time,
        'state_episodes': {n: sum(1 for s, _ in episodes if rows[s]['state'] == n)
                           for n in names},
        'stopped_s': float(sum(dt[i] for i, r in enumerate(rows) if r['v'] < 0.1)),
        'stopped_after_first_path_s': float(sum(
            dt[i] for i, r in enumerate(rows) if r['v'] < 0.1 and r['path_seen'])),
        'mean_speed_mps': float(np.mean([r['v'] for r in rows])),
        'ekf_error_m': {'mean': float(err.mean()), 'rmse': float(np.sqrt((err ** 2).mean())),
                        'p95': float(np.percentile(err, 95)), 'max': float(err.max()),
                        'samples': int(len(err))} if len(err) else None,
        'time_moving_s': float(sum(dt[i] for i, r in enumerate(rows) if r['v'] >= 0.1)),
        'mean_speed_when_moving_mps': float(np.mean([r['v'] for r in drive])),
        'cross_track_after_first_path_m': {
            'mean': float(cte.mean()), 'max': float(cte.max()),
            'max_at_s': rmax['t'], 'ekf_error_at_max': rmax['ekf_err'],
            'state_at_max': rmax['state'], 'speed_at_max': rmax['v']},
        'cross_track_after_settle_m': {
            'from_s': first_path + settle_s,
            'mean': float(np.mean([r['cte'] for r in rows if r['t'] >= first_path + settle_s])),
            'max': float(max(r['cte'] for r in rows if r['t'] >= first_path + settle_s)),
            'max_at_s': max((r for r in rows if r['t'] >= first_path + settle_s),
                            key=lambda r: r['cte'])['t']},
        'cross_track_with_startup_m': {
            'mean': float(np.mean([r['cte'] for r in rows])),
            'max': float(max(r['cte'] for r in rows)),
            'max_at_s': max(rows, key=lambda r: r['cte'])['t']},
        'pose_used_to_path_m': {'mean': float(pose_cte.mean()), 'max': float(pose_cte.max())},
        'trigger2_pose_to_nearest_waypoint_m': {'max': float(devs.max()),
                                                'max_at_s': r_dev['t'],
                                                'ticks_over_max_deviation': int((devs > max_dev).sum()),
                                                'max_deviation': max_dev},
        'trigger1_ticks_with_standing_vehicle_on_path': int(sum(r['trig1'] for r in rows)),
        'behavior_recomputed_differs_ticks': mism,
        'ticks': len(rows),
    }
    json.dump(out, open(os.path.join(a.out_dir, f'analysis_{a.name}.json'), 'w'), indent=1)

    lines = [f'# {a.name}: behavior episodes other than LANE_FOLLOW (t from the first tick, s)',
             '# start  end  dur  state  | true speed at start, min | light | nearest track ahead'
             ' (dist along path, class, id, speed) | nearest real object ahead (dist, class,'
             ' off path, speed) | EKF error | cmd throttle/brake | recomputed state']
    for s, e in eps:
        r, seg = rows[s], rows[s:e + 1]
        lines.append(
            f"{r['t']:7.2f} {rows[e]['t']:7.2f} {rows[e]['t'] - r['t'] + 0.05:5.2f}  "
            f"{r['state']:<18} | v {r['v']:.2f}, min {min(q['v'] for q in seg):.2f} | "
            f"{r['light']} {r['light_dist']:.1f} | "
            f"trk {r['trk_dist']:.1f} {r['trk_cls']} {r['trk_id']} {r['trk_speed']:.2f} | "
            f"gt {r['gt_dist']:.1f} {r['gt_cls']} {r['gt_off_path']:.2f} {r['gt_speed']:.2f} | "
            f"ekf {r['ekf_err']:.2f} | cmd {r['throttle']:.2f}/{r['brake']:.2f} | "
            f"{r['recomputed']}")
    open(os.path.join(a.out_dir, f'episodes_{a.name}.txt'), 'w').write('\n'.join(lines) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
