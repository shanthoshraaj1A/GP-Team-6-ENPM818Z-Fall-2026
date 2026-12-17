"""Final Report: every run's numbers, from its bag, its scenario log and its scores.

    cd ads_pipeline
    python3 -m tools.final.final_events --data $HOME/final_data --results ../results/final

For every run with a <name>_metrics.json in --results, it reads the bag
($DATA/<name>), the scenario log (<name>.json, none for the baseline) and
the scenario report (<name>_report.txt), and writes:

  events_<name>.txt   what the car did around each scripted event: each log
                      event with the car's speed, behavior state and target
                      speed then; for each scenario actor, when the detector
                      (a box of its class within 5 deg of its bearing), fusion
                      (an object within 2.5 m) and the tracker (a track within
                      2.5 m) first had it, how often while it was in view, the
                      first reaction after it started to move, the stop, the
                      closest approach; the collisions; the time in each state.
  timeline_<name>.csv one row per tick: speed, state, target, command, counts.
  runs_table.txt/.csv/.tex  every run's metrics and scenario numbers.
  movement.txt        how much each number moved between a scenario's runs.
  perception.txt      detector and tracker hit rates by class and distance,
                      every run (rain against the baseline).

Times are sim time, the scenario log's clock (also the bag stamps). "In view"
is the scenario report's: within 40 m of the car and inside the camera's
110 deg. The scored drive ends where evaluate_run's does (2 m from the goal).
"""
import argparse
import csv
import glob
import importlib.util
import json
import math
import os
import re

import numpy as np
import yaml

from tools import bag_io
from tools.evaluate_run import arrival_index

TOPICS = ['/ground_truth/ego', '/ground_truth/objects', '/planning/path',
          '/behavior/state', '/behavior/target_speed', '/control/vehicle_cmd',
          '/perception/tracks', '/perception/detections', '/perception/fused_objects',
          '/ground_truth/collision']
REACT = ('EMERGENCY_STOP', 'OBSTACLE_AVOIDANCE', 'STOP')
MAX_M, HALF_FOV, MATCH_M, BEARING_DEG = 40.0, math.radians(55.0), 2.5, 5.0
BINS = ((0, 10), (10, 20), (20, 40))
EVENTS = ('walker triggered', 'walker starts to cross', 'walker reached the far side',
          'red-light runner released')


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def car_frame(x, y, yaw, px, py):
    dx, dy = px - x, py - y
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


def scenario_points(course):
    """Crossing point (walkers) or junction center (runner) of every scenario actor."""
    path = os.path.join(course, 'final_report', 'final_scenario.py')
    spec = importlib.util.spec_from_file_location('final_scenario', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    pts = {}
    for sc in m.SCENARIOS.values():
        for c in sc['cars']:
            pts[c['name']] = tuple(c['center'])
        for w in sc['walkers']:
            pts[w['name']] = tuple(w['at'])
    return pts


class Run:
    def __init__(self, bag, width, focal):
        d = bag_io.read(bag, TOPICS)
        ego = d['/ground_truth/ego']
        self.t = np.array([s for s, _ in ego])
        self.xy = np.array([[m.pose.pose.position.x, m.pose.pose.position.y] for _, m in ego])
        self.v = np.array([math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y) for _, m in ego])
        self.yaw = np.array([yaw_of(m.pose.pose.orientation) for _, m in ego])
        paths = [np.array([[q.pose.position.x, q.pose.position.y] for q in m.poses])
                 for _, m in d['/planning/path'] if len(m.poses) >= 2]
        self.k_end = arrival_index(paths[0], self.xy) if paths else len(self.t) - 1
        self.t_end = self.t[self.k_end]
        sp, st = d['/behavior/target_speed'], d['/behavior/state']
        n = min(len(sp), len(st))          # published together; the state has no header
        self.bt = np.array([s for s, _ in sp[:n]])
        self.target = [m.twist.linear.x for _, m in sp[:n]]
        self.state = [m.data for _, m in st[:n]]
        cmd = d['/control/vehicle_cmd']
        self.ct = np.array([s for s, _ in cmd])
        self.cmd = [(m.throttle, m.brake, m.steer) for _, m in cmd]
        self.tt = np.array([s for s, _ in d['/perception/tracks']])
        self.tracks = [[(o.id, o.class_id, o.position.x, o.position.y) for o in m.objects]
                       for _, m in d['/perception/tracks']]
        self.gt = {round(s, 3): {o.id: (o.results[0].hypothesis.class_id if o.results else '?',
                                        o.bbox.center.position.x, o.bbox.center.position.y)
                                 for o in m.detections}
                   for s, m in d['/ground_truth/objects']}
        self.dt = np.array([s for s, _ in d['/perception/detections']])
        self.dets = [[(o.results[0].hypothesis.class_id if o.results else '?',
                       o.results[0].hypothesis.score if o.results else math.nan,
                       math.degrees(math.atan2(width / 2 - o.bbox.center.position.x, focal)))
                      for o in m.detections] for _, m in d['/perception/detections']]
        self.ft = np.array([s for s, _ in d['/perception/fused_objects']])
        self.fused = [[(o.results[0].hypothesis.class_id if o.results else '?',
                        o.bbox.center.position.x, o.bbox.center.position.y) for o in m.detections]
                      for _, m in d['/perception/fused_objects']]
        self.collisions = [(float(m.data.split()[0]), m.data.split()[1])
                           for _, m in d['/ground_truth/collision']]

    @staticmethod
    def near(stamps, t, tol=0.15):
        if not len(stamps):
            return None
        k = int(np.argmin(np.abs(stamps - t)))
        return k if abs(stamps[k] - t) <= tol else None

    def ego_at(self, t):
        return int(np.argmin(np.abs(self.t - t)))

    def behavior_at(self, t):
        k = self.near(self.bt, t, 0.5)
        return ('?', math.nan) if k is None else (self.state[k], self.target[k])

    def objects_at(self, k):
        return self.gt.get(round(self.t[k], 3), {})

    def sighting(self, k, ox, oy):
        """(distance, bearing deg) of a map point from the car at tick k, or None out of view."""
        fx, fy = car_frame(self.xy[k][0], self.xy[k][1], self.yaw[k], ox, oy)
        dist = math.hypot(fx, fy)
        bearing = math.atan2(fy, fx)
        if dist > MAX_M or abs(bearing) > HALF_FOV:
            return None
        return dist, math.degrees(bearing)

    def has_box(self, t, cls, bearing):
        k = self.near(self.dt, t)
        return k is not None and any(c == cls and abs(b - bearing) <= BEARING_DEG
                                     for c, _, b in self.dets[k])

    def has_fused(self, t, ox, oy):
        k = self.near(self.ft, t)
        return k is not None and any(math.hypot(x - ox, y - oy) <= MATCH_M for _, x, y in self.fused[k])

    def has_track(self, t, ox, oy):
        k = self.near(self.tt, t)
        return k is not None and any(math.hypot(x - ox, y - oy) <= MATCH_M
                                     for _, _, x, y in self.tracks[k])


def fmt_t(t):
    return 'never' if t is None else f'{t:.2f} s'


def actor_section(r, name, aid, point, ev_times):
    out = [f'[{name}] (CARLA id {aid})']
    aid = str(aid)
    first = {'view': None, 'box': None, 'fused': None, 'track': None}
    n = {'view': 0, 'box': 0, 'fused': 0, 'track': 0}
    closest, low15, stop = None, None, None
    start = ev_times.get('walker starts to cross') or ev_times.get('red-light runner released')
    for k in range(r.k_end + 1):
        o = r.objects_at(k).get(aid)
        if o is None:
            continue
        cls, ox, oy = o
        dist = math.hypot(ox - r.xy[k][0], oy - r.xy[k][1])
        if closest is None or dist < closest[0]:
            closest = (dist, r.t[k], r.v[k])
        if dist <= 15.0:
            low15 = r.v[k] if low15 is None else min(low15, r.v[k])
        if stop is None and start is not None and r.t[k] >= start and dist <= 20.0 and r.v[k] < 0.1:
            fx, fy = car_frame(r.xy[k][0], r.xy[k][1], r.yaw[k], ox, oy)
            stop = (r.t[k], dist, fx, fy)
        s = r.sighting(k, ox, oy)
        if s is None:
            continue
        t = r.t[k]
        n['view'] += 1
        first['view'] = first['view'] if first['view'] is not None else t
        for key, ok in (('box', r.has_box(t, cls, s[1])), ('fused', r.has_fused(t, ox, oy)),
                        ('track', r.has_track(t, ox, oy))):
            if ok:
                n[key] += 1
                if first[key] is None:
                    first[key] = t
    for what in EVENTS:
        if what in ev_times:
            t = ev_times[what]
            k = r.ego_at(t)
            o = r.objects_at(k).get(aid)
            dist = math.hypot(o[1] - r.xy[k][0], o[2] - r.xy[k][1]) if o else math.nan
            st, tg = r.behavior_at(t)
            out.append(f'  {t:7.2f} s  {what}: car {r.v[k]:.2f} m/s, {dist:.1f} m from it, '
                       f'behavior {st} (target {tg:.2f} m/s)')
    out.append(f'  in view (40 m, camera): first at {fmt_t(first["view"])}, {n["view"]} ticks')
    for key, label in (('box', 'detector box'), ('fused', 'fused object'), ('track', 'track')):
        share = f'{n[key]} of {n["view"]}' + (f' ({100 * n[key] / n["view"]:.0f} %)' if n['view'] else '')
        out.append(f'  {label}: first at {fmt_t(first[key])}; in view with one: {share}')
    if start is not None:
        react = next((i for i, s in enumerate(r.state) if r.bt[i] >= start and s in REACT), None)
        brake = next((i for i, c in enumerate(r.cmd) if r.ct[i] >= start and c[1] > 0.0), None)
        if react is not None:
            k = r.ego_at(r.bt[react])
            o = r.objects_at(k).get(aid)
            dist = math.hypot(o[1] - r.xy[k][0], o[2] - r.xy[k][1]) if o else math.nan
            out.append(f'  first {r.state[react]} after it started: {r.bt[react]:.2f} s '
                       f'({r.bt[react] - start:+.2f} s), car {r.v[k]:.2f} m/s, {dist:.1f} m from it')
        else:
            out.append('  no STOP / EMERGENCY_STOP / OBSTACLE_AVOIDANCE after it started')
        if brake is not None:
            out.append(f'  first brake after it started: {r.ct[brake]:.2f} s ({r.ct[brake] - start:+.2f} s), '
                       f'brake {r.cmd[brake][1]:.2f}')
        seq, last = [], None
        for i, s in enumerate(r.state):
            if start - 1.0 <= r.bt[i] <= start + 8.0 and s != last:
                seq.append(f'{r.bt[i]:.2f} {s} ({r.target[i]:.1f})')
                last = s
        out.append('  behavior from 1 s before to 8 s after: ' + ', '.join(seq))
    if stop:
        out.append(f'  car stopped at {stop[0]:.2f} s, {stop[1]:.1f} m from it '
                   f'({stop[2]:.1f} m ahead, {stop[3]:+.1f} m left of the car)')
    elif start is not None:
        out.append('  car did not stop within 20 m of it after it started')
    if closest:
        out.append(f'  closest {closest[0]:.2f} m at {closest[1]:.2f} s, car {closest[2]:.2f} m/s; '
                   f'lowest speed within 15 m: {"n/a" if low15 is None else f"{low15:.2f} m/s"}')
    if point:
        d = np.hypot(r.xy[:r.k_end + 1, 0] - point[0], r.xy[:r.k_end + 1, 1] - point[1])
        k = int(np.argmin(d))
        out.append(f'  car nearest its crossing point {point}: {r.t[k]:.2f} s ({d[k]:.1f} m), {r.v[k]:.2f} m/s')
    return out, dict(first=first, n=n, closest=closest, stop=stop)


def perception_rates(r):
    """{(class, bin): [in view, box, track]} over the scored drive, all objects."""
    acc = {}
    for k in range(r.k_end + 1):
        t = r.t[k]
        for oid, (cls, ox, oy) in r.objects_at(k).items():
            s = r.sighting(k, ox, oy)
            if s is None or s[0] < 1.5:
                continue
            b = next(bb for bb in BINS if bb[0] <= s[0] < bb[1] or (bb[1] == 40 and s[0] <= 40))
            a = acc.setdefault((cls, b), [0, 0, 0])
            a[0] += 1
            a[1] += r.has_box(t, cls, s[1])
            a[2] += r.has_track(t, ox, oy)
    return acc


def state_times(r):
    tot = {}
    for i in range(len(r.state) - 1):
        if r.bt[i] > r.t_end:
            break
        tot[r.state[i]] = tot.get(r.state[i], 0.0) + (r.bt[i + 1] - r.bt[i])
    return tot


def report_numbers(path):
    out = {'share': None, 'actors': {}}
    if not os.path.exists(path):
        return out
    for line in open(path):
        m = re.search(r'perception: (\d+) of (\d+) .*: ([\d.]+) %', line)
        if m:
            out['share'] = (int(m.group(1)), int(m.group(2)), float(m.group(3)))
        m = re.match(r'(\S+) \(id \d+\): closest ([\d.]+) m at ([\d.]+) s, your car at ([\d.]+) m/s; '
                     r'lowest speed while within 15 m: (\S+)', line)
        if m:
            out['actors'][m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)), m.group(5))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.expanduser('~/final_data'))
    ap.add_argument('--results', default='../results/final')
    ap.add_argument('--course', default=os.path.expanduser('~/enpm818z_ws/src/enpm818z-fall-2026-carla-ros'))
    ap.add_argument('--config', default='config/carla_config.yaml')
    ap.add_argument('--runs', nargs='*', default=None, help='run names (default: every *_metrics.json)')
    ap.add_argument('--only-events', action='store_true',
                    help='write only events_<run>.txt and timeline_<run>.csv (the boundary runs)')
    a = ap.parse_args()
    cam = yaml.safe_load(open(a.config))['sensor_manager']['ros__parameters']['camera']
    width, fov = float(cam['width']), math.radians(float(cam['fov']))
    focal = width / 2 / math.tan(fov / 2)
    points = scenario_points(a.course)
    names = a.runs or sorted(os.path.basename(p)[:-len('_metrics.json')]
                             for p in glob.glob(os.path.join(a.results, '*_metrics.json')))
    rows, perc = [], {}
    for name in names:
        r = Run(os.path.join(a.data, name), width, focal)
        metrics = json.load(open(os.path.join(a.results, f'{name}_metrics.json')))
        log_path = os.path.join(a.results, f'{name}.json')
        log = json.load(open(log_path)) if os.path.exists(log_path) else None
        rep = report_numbers(os.path.join(a.results, f'{name}_report.txt'))
        scen = log['scenario'] if log else 'baseline'
        out = [f'run {name} (scenario {scen}); sim time = the scenario log clock',
               f'first tick {r.t[0]:.2f} s; scored drive ends {r.t_end:.2f} s '
               f'(arrived after {metrics["duration_s"]:.2f} s)']
        summary = dict(run=name, scenario=scen, **{k: metrics[k] for k in metrics})
        if rep['share']:
            summary['tracked_share'] = f'{rep["share"][2]:.1f} % ({rep["share"][0]} of {rep["share"][1]})'
        if log:
            for e in log['events']:
                if e['what'] not in EVENTS:
                    out.append(f'  log {e["sim_t"]:7.2f} s  {e["what"]} '
                               + ', '.join(f'{k} {v}' for k, v in e.items() if k not in ('sim_t', 'what')))
            for name_a, aid in log['actors'].items():
                ev = {e['what']: e['sim_t'] for e in log['events'] if e.get('name') == name_a}
                lines, res = actor_section(r, name_a, aid, points.get(name_a), ev)
                out += lines
                rp = rep['actors'].get(name_a)
                if rp:
                    summary[f'{name_a}_closest_m'] = rp[0]
                    summary[f'{name_a}_lowest_within_15m'] = rp[3]
                summary[f'{name_a}_events'] = ', '.join(f'{w.split()[-1] if "released" not in w else "released"} '
                                                        f'{t:.2f}' for w, t in ev.items())
                if res['stop']:
                    summary[f'{name_a}_stop_m'] = round(res['stop'][1], 1)
        cols = [c for c in r.collisions if c[0] <= r.t_end]
        out.append(f'collisions (CARLA sensor, scored drive): {len(cols)}')
        for t, what in cols:
            k = r.ego_at(t)
            objs = sorted(((math.hypot(x - r.xy[k][0], y - r.xy[k][1]), oid, c)
                           for oid, (c, x, y) in r.objects_at(k).items()), key=lambda z: z[0])[:1]
            near = f', nearest object {objs[0][1]} ({objs[0][2]}) {objs[0][0]:.1f} m' if objs else ''
            out.append(f'  {t:.2f} s  {what}, car {r.v[k]:.2f} m/s{near}')
        st = state_times(r)
        out.append('time in each behavior state (scored drive): '
                   + ', '.join(f'{k} {v:.2f} s' for k, v in sorted(st.items())))
        stopped = float(np.sum(r.v[:r.k_end + 1] < 0.1)) * 0.05
        out.append(f'time stopped (below 0.1 m/s): {stopped:.2f} s')
        summary['estop_s'] = round(st.get('EMERGENCY_STOP', 0.0), 2)
        summary['stopped_s'] = round(stopped, 2)
        p = perception_rates(r)
        perc[name] = p
        nb = [len(x) for x, s in zip(r.dets, r.dt) if s <= r.t_end]
        nf = [len(x) for x, s in zip(r.fused, r.ft) if s <= r.t_end]
        ntr = [len(x) for x, s in zip(r.tracks, r.tt) if s <= r.t_end]
        out.append(f'per message (scored drive): {np.mean(nb):.2f} boxes, {np.mean(nf):.2f} fused objects, '
                   f'{np.mean(ntr):.2f} tracks')
        text = '\n'.join(out) + '\n'
        open(os.path.join(a.results, f'events_{name}.txt'), 'w').write(text)
        print(text)
        with open(os.path.join(a.results, f'timeline_{name}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t', 'x', 'y', 'v', 'state', 'target', 'throttle', 'brake', 'steer',
                        'boxes', 'fused', 'tracks'])
            for k in range(len(r.t)):
                t = r.t[k]
                st_, tg = r.behavior_at(t)
                kc = Run.near(r.ct, t, 0.5)
                c = r.cmd[kc] if kc is not None else (math.nan,) * 3
                kd, kf, kt = Run.near(r.dt, t), Run.near(r.ft, t), Run.near(r.tt, t)
                w.writerow([f'{t:.3f}', f'{r.xy[k][0]:.2f}', f'{r.xy[k][1]:.2f}', f'{r.v[k]:.3f}', st_,
                            f'{tg:.2f}', f'{c[0]:.2f}', f'{c[1]:.2f}', f'{c[2]:.3f}',
                            '' if kd is None else len(r.dets[kd]), '' if kf is None else len(r.fused[kf]),
                            '' if kt is None else len(r.tracks[kt])])
        rows.append(summary)
    if a.only_events:
        return
    keys = ['run', 'scenario', 'route_completion', 'collisions', 'pedestrian_hits', 'red_light_violations',
            'cross_track_mean_m', 'cross_track_max_m', 'mean_speed_mps', 'replans', 'duration_s',
            'tracked_share', 'estop_s', 'stopped_s']
    extra = sorted({k for r_ in rows for k in r_} - set(keys))
    with open(os.path.join(a.results, 'runs_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys + extra)
        w.writeheader()
        for r_ in rows:
            w.writerow(r_)
    lines = []
    for r_ in rows:
        lines.append(f'{r_["run"]:<16} {r_["scenario"]:<12} completion {r_["route_completion"]:.3f}  '
                     f'col {r_["collisions"]} ped {r_["pedestrian_hits"]} red {r_["red_light_violations"]}  '
                     f'cte {r_["cross_track_mean_m"]:.3f}/{r_["cross_track_max_m"]:.3f} m  '
                     f'speed {r_["mean_speed_mps"]:.2f} m/s  replans {r_["replans"]}  '
                     f'duration {r_["duration_s"]:.2f} s  tracked {r_.get("tracked_share", "-")}  '
                     f'E-stop {r_["estop_s"]:.2f} s  stopped {r_["stopped_s"]:.2f} s')
        for k in extra:
            if k in r_:
                lines.append(f'    {k}: {r_[k]}')
    open(os.path.join(a.results, 'runs_table.txt'), 'w').write('\n'.join(lines) + '\n')
    tex = ['% every number from <run>_metrics.json and <run>_report.txt (tools/final/final_events.py)',
           r'\begin{tabular}{@{}l r r r r r r r r@{}}', r'\toprule',
           r'Run & Compl. & Coll. & Ped. & Red & CTE mean (m) & Speed (m/s) & Arrived (s) & Tracked (\%) \\',
           r'\midrule']
    for r_ in rows:
        share = r_.get('tracked_share', '-').split(' %')[0]
        tex.append(f'{r_["run"].replace("_", chr(92) + "_")} & {r_["route_completion"]:.3f} & '
                   f'{r_["collisions"]} & {r_["pedestrian_hits"]} & {r_["red_light_violations"]} & '
                   f'{r_["cross_track_mean_m"]:.3f} & {r_["mean_speed_mps"]:.2f} & '
                   f'{r_["duration_s"]:.2f} & {share} \\\\')
    tex += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(a.results, 'runs_table.tex'), 'w').write('\n'.join(tex) + '\n')
    mv = []
    by = {}
    for r_ in rows:
        by.setdefault(r_['scenario'], []).append(r_)
    for sc, rs in by.items():
        if len(rs) < 2:
            continue
        mv.append(f'{sc}: ' + ' vs '.join(x['run'] for x in rs))
        for k in ['route_completion', 'collisions', 'pedestrian_hits', 'red_light_violations',
                  'cross_track_mean_m', 'cross_track_max_m', 'mean_speed_mps', 'duration_s',
                  'estop_s', 'stopped_s'] + [k for k in extra if k.endswith(('_closest_m', '_stop_m'))]:
            vals = [x.get(k) for x in rs]
            if any(v is None for v in vals):
                continue
            spread = max(vals) - min(vals)
            mv.append(f'  {k}: ' + ', '.join(f'{v:.3f}' if isinstance(v, float) else str(v) for v in vals)
                      + f'  (moved {spread:.3f})')
        shares = [x.get('tracked_share', '-') for x in rs]
        mv.append('  tracked_share: ' + ', '.join(shares))
    open(os.path.join(a.results, 'movement.txt'), 'w').write('\n'.join(mv) + '\n')
    pl = ['detector (box of the class within 5 deg of the bearing) and tracker (track within 2.5 m)',
          'hits on real objects in view (40 m, 110 deg camera), scored drive: hits of sightings']
    for name, p in perc.items():
        pl.append(f'{name}:')
        for cls in ('vehicle', 'pedestrian'):
            parts = []
            for b in BINS:
                n_, box, trk = p.get((cls, b), [0, 0, 0])
                if n_:
                    parts.append(f'{b[0]}-{b[1]} m: box {box}/{n_} ({100 * box / n_:.0f} %), '
                                 f'track {trk}/{n_} ({100 * trk / n_:.0f} %)')
            pl.append(f'  {cls}: ' + ('; '.join(parts) if parts else 'none in view'))
    open(os.path.join(a.results, 'perception.txt'), 'w').write('\n'.join(pl) + '\n')
    json.dump({name: {f'{cls} {b[0]}-{b[1]}': v for (cls, b), v in p.items()} for name, p in perc.items()},
              open(os.path.join(a.results, 'perception.json'), 'w'), indent=1)
    print('\n'.join(pl))


if __name__ == '__main__':
    main()
