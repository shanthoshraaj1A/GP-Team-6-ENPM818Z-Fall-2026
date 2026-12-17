"""Final Report: what every node published at one moment of a scenario run.

    cd ads_pipeline
    python3 -m tools.final.final_moment --bag $HOME/final_data/crossing_1 --at 61.2 \
        --before 3 --step 0.5 --out ../results/final/moment_crossing_1_61.txt

--at is sim time, the clock of the scenario log (final_scenario.py's sim_t)
and of the bag stamps. For each step from --at minus --before to --at, it
prints what each node published nearest that time:
  CARLA truth: the car, and every real object within --radius m (car frame:
    x ahead, y left), with its class, speed and size;
  detector (/perception/detections): every box, its class and score, and
    the bearing of its center (degrees, + left), from the camera's width and
    field of view in the rig YAML;
  fusion (/perception/fused_objects): every object, car frame;
  tracker (/perception/tracks): every track, car frame, with its speed;
  localization: the EKF pose against the true car;
  planner: paths published so far; behavior: state and target speed;
  controller: throttle, brake, steer; the light ahead.
Use --names to label the scenario's actors (the 'actors' of its log).
"""
import argparse
import json
import math

import numpy as np
import yaml

from tools import bag_io
from tools.evaluate_run import lights_on_sim_clock, read_light_records

TOPICS = ['/ground_truth/ego', '/ground_truth/objects', '/planning/path',
          '/behavior/state', '/behavior/target_speed', '/control/vehicle_cmd',
          '/localization/pose', '/perception/tracks', '/perception/detections',
          '/perception/fused_objects']


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def car_frame(car, xy):
    dx, dy = xy[0] - car[0], xy[1] - car[1]
    c, s = math.cos(car[2]), math.sin(car[2])
    return c * dx + s * dy, -s * dx + c * dy


def nearest(stamps, t):
    return int(np.argmin(np.abs(np.asarray(stamps) - t))) if len(stamps) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--at', type=float, required=True, help='sim time (s), the log clock')
    ap.add_argument('--before', type=float, default=3.0)
    ap.add_argument('--step', type=float, default=0.5)
    ap.add_argument('--radius', type=float, default=40.0)
    ap.add_argument('--config', default='config/carla_config.yaml')
    ap.add_argument('--names', default='', help='scenario log (json): labels its actors')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    cam = yaml.safe_load(open(a.config))['sensor_manager']['ros__parameters']['camera']
    width, fov = float(cam['width']), math.radians(float(cam['fov']))
    focal = width / 2 / math.tan(fov / 2)
    names = {}
    if a.names:
        names = {str(v): k for k, v in json.load(open(a.names)).get('actors', {}).items()}

    d = bag_io.read(a.bag, TOPICS)
    ego = d['/ground_truth/ego']
    te = [t for t, _ in ego]
    stamps = {k: [t for t, _ in v] for k, v in d.items()}
    lights = {round(t, 3): (s, dist) for t, s, dist, _ in
              lights_on_sim_clock(read_light_records(a.bag))}
    states = d['/behavior/state']
    prev, out = {}, [f'bag {a.bag}; sim time = the scenario log clock; first tick at {te[0]:.2f} s']
    for t in np.arange(a.at - a.before, a.at + 1e-9, a.step):
        i = nearest(te, t)
        m = ego[i][1]
        car = (m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation))
        v = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)
        out.append(f'--- sim {t:.2f} s ({t - te[0]:.2f} s from the first tick)')
        out.append(f'CARLA: our car x {car[0]:.2f} y {car[1]:.2f} yaw {car[2]:.3f}, speed {v:.2f} m/s')
        light = lights.get(round(te[i], 3))
        if light:
            out.append(f'CARLA: light ahead {light[0]}, stop line {light[1]:.1f} m ahead')
        gm = d['/ground_truth/objects'][nearest(stamps['/ground_truth/objects'], t)][1]
        rows, cur = [], {}
        for o in gm.detections:
            p = o.bbox.center.position
            cur[o.id] = (p.x, p.y)
            fx, fy = car_frame(car, (p.x, p.y))
            if 1.5 < math.hypot(fx, fy) <= a.radius:
                pv = prev.get(o.id)
                ov = math.hypot(p.x - pv[0], p.y - pv[1]) / a.step if pv else math.nan
                cls = o.results[0].hypothesis.class_id if o.results else '?'
                s = o.bbox.size
                tag = f' [{names[o.id]}]' if o.id in names else ''
                rows.append((fx, f'  truth {o.id:>4} {cls:<10} {fx:6.1f} ahead {fy:+6.1f} left '
                                 f'(bearing {math.degrees(math.atan2(fy, fx)):+5.1f} deg) '
                                 f'speed {ov:4.2f}  size {s.x:.1f} x {s.y:.1f} m{tag}'))
        prev = cur
        out.append(f'CARLA: real objects within {a.radius:.0f} m: {len(rows)}')
        out += [r for _, r in sorted(rows)]
        k = nearest(stamps['/perception/detections'], t)
        if k is None:
            out.append('detector: (not in this bag)')
        else:
            dt, dm = d['/perception/detections'][k]
            rows = []
            for o in dm.detections:
                u = o.bbox.center.position.x
                h = o.results[0].hypothesis if o.results else None
                bearing = math.degrees(math.atan2(width / 2 - u, focal))
                rows.append((-bearing, f'  box {h.class_id if h else "?":<10} score '
                                       f'{h.score if h else math.nan:.2f}  bearing {bearing:+5.1f} deg  '
                                       f'{o.bbox.size_x:.0f} x {o.bbox.size_y:.0f} px'))
            out.append(f'detector: {len(rows)} box(es), message at sim {dt:.2f} s')
            out += [r for _, r in sorted(rows)]
        k = nearest(stamps['/perception/fused_objects'], t)
        if k is None:
            out.append('fusion: (not in this bag)')
        else:
            ft, fm = d['/perception/fused_objects'][k]
            rows = []
            for o in fm.detections:
                p = o.bbox.center.position
                fx, fy = car_frame(car, (p.x, p.y))
                cls = o.results[0].hypothesis.class_id if o.results else '?'
                rows.append((fx, f'  fused {cls:<10} {fx:6.1f} ahead {fy:+6.1f} left  '
                                 f'size {o.bbox.size.x:.1f} x {o.bbox.size.y:.1f} m'))
            out.append(f'fusion: {len(rows)} object(s), message at sim {ft:.2f} s')
            out += [r for _, r in sorted(rows)]
        tt, trk = d['/perception/tracks'][nearest(stamps['/perception/tracks'], t)]
        rows = []
        for o in trk.objects:
            fx, fy = car_frame(car, (o.position.x, o.position.y))
            if math.hypot(fx, fy) <= a.radius:
                rows.append((fx, f'  track {o.id:>4} {o.class_id:<10} {fx:6.1f} ahead {fy:+6.1f} left  '
                                 f'speed {math.hypot(o.velocity.x, o.velocity.y):.2f}'))
        out.append(f'tracker: {len(rows)} track(s) within {a.radius:.0f} m, message at sim {tt:.2f} s')
        out += [r for _, r in sorted(rows)]
        kp = d['/localization/pose'][nearest(stamps['/localization/pose'], t)][1]
        ex, ey = car_frame(car, (kp.pose.position.x, kp.pose.position.y))
        out.append(f'localization: EKF pose {ex:+.2f} m ahead, {ey:+.2f} m left of the true car')
        npath = sum(1 for tp in stamps['/planning/path'] if tp <= t + 1e-6)
        out.append(f'planner: {npath} path(s) published so far')
        # /behavior/state has no header (its bag time is the wall clock): it is
        # published with /behavior/target_speed, so pair them by index.
        j = nearest(stamps['/behavior/target_speed'], t)
        out.append(f'behavior: {states[j][1].data if j < len(states) else "?"}, target '
                   f'{d["/behavior/target_speed"][j][1].twist.linear.x:.2f} m/s')
        c = d['/control/vehicle_cmd'][nearest(stamps['/control/vehicle_cmd'], t)][1]
        out.append(f'controller: throttle {c.throttle:.2f}  brake {c.brake:.2f}  steer {c.steer:+.3f}')
    text = '\n'.join(out) + '\n'
    print(text)
    if a.out:
        open(a.out, 'w').write(text)


if __name__ == '__main__':
    main()
