"""GP4 Task 5: what every node published at one moment of a run.

    cd ads_pipeline
    python3 -m tools.gp4_moment --bag $HOME/gp4_data/run_ekf --at 107.65 \
        --out ../results/gp4/failure_ekf_107.txt

--at is in seconds from the run's first tick (the t of
tools/gp4_analysis.py's timeline). Prints, for the tick at that time:
the true car and the EKF pose; the planner's path (how many were
published so far); the behavior state and target speed; the controller's
command; the light; every track and every real object (CARLA's ground
truth) within --radius meters, in the car's frame (x ahead, y left), with
their speeds. Repeated for --before seconds before it, every --step s, to
show when the tracks appeared.
"""
import argparse
import math

import numpy as np

from tools import bag_io
from tools.evaluate_run import lights_on_sim_clock, read_light_records

TOPICS = ['/ground_truth/ego', '/ground_truth/objects', '/planning/path',
          '/behavior/state', '/behavior/target_speed', '/control/vehicle_cmd',
          '/localization/pose', '/perception/tracks']


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def car_frame(car, xy):
    dx, dy = xy[0] - car[0], xy[1] - car[1]
    c, s = math.cos(car[2]), math.sin(car[2])
    return c * dx + s * dy, -s * dx + c * dy


def nearest(stamps, t):
    return int(np.argmin(np.abs(np.asarray(stamps) - t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--at', type=float, required=True)
    ap.add_argument('--before', type=float, default=3.0)
    ap.add_argument('--step', type=float, default=0.5)
    ap.add_argument('--radius', type=float, default=40.0)
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    d = bag_io.read(a.bag, TOPICS)
    ego = d['/ground_truth/ego']
    t0 = ego[0][0]
    te = [t for t, _ in ego]
    lights = {round(t, 3): (s, dist) for t, s, dist, _ in
              lights_on_sim_clock(read_light_records(a.bag))}
    sp = d['/behavior/target_speed']
    states = [m.data for _, m in d['/behavior/state']]
    ts = [t for t, _ in sp]
    tk = [t for t, _ in d['/localization/pose']]
    tt = [t for t, _ in d['/perception/tracks']]
    to = [t for t, _ in d['/ground_truth/objects']]
    tc = [t for t, _ in d['/control/vehicle_cmd']]
    prev = {}
    out = []
    times = np.arange(a.at - a.before, a.at + 1e-9, a.step)
    for rel in times:
        t = t0 + rel
        m = ego[nearest(te, t)][1]
        car = (m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation))
        v = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)
        k = d['/localization/pose'][nearest(tk, t)][1]
        ex, ey = car_frame(car, (k.pose.position.x, k.pose.position.y))
        i = nearest(ts, t)
        c = d['/control/vehicle_cmd'][nearest(tc, t)][1]
        npath = sum(1 for tp, _ in d['/planning/path'] if tp <= t + 1e-6)
        light = lights.get(round(ego[nearest(te, t)][0], 3), ('?', math.nan))
        out.append(f'--- t = {rel:.2f} s (sim {t:.2f})')
        out.append(f'car (truth): x {car[0]:.2f}  y {car[1]:.2f}  yaw {car[2]:.3f}  speed {v:.2f} m/s')
        out.append(f'EKF pose (localization): {ex:+.2f} m ahead, {ey:+.2f} m left of the true car')
        out.append(f'planner: {npath} path(s) published so far')
        out.append(f'behavior: {states[i] if i < len(states) else "?"}, '
                   f'target {sp[i][1].twist.linear.x:.2f} m/s')
        out.append(f'controller: throttle {c.throttle:.2f}  brake {c.brake:.2f}  steer {c.steer:+.3f}')
        out.append(f'light: {light[0]}, stop line {light[1]:.1f} m ahead')
        trk = d['/perception/tracks'][nearest(tt, t)][1]
        rows = []
        for o in trk.objects:
            fx, fy = car_frame(car, (o.position.x, o.position.y))
            if math.hypot(fx, fy) <= a.radius:
                rows.append((fx, f'  track {o.id:>4} {o.class_id:<10} {fx:6.1f} ahead {fy:+5.1f} left'
                                 f'  speed {math.hypot(o.velocity.x, o.velocity.y):.2f}'))
        out.append(f'tracks within {a.radius:.0f} m: {len(rows)}')
        out += [r for _, r in sorted(rows)]
        gm = d['/ground_truth/objects'][nearest(to, t)][1]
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
                rows.append((fx, f'  truth {o.id:>4} {cls:<10} {fx:6.1f} ahead {fy:+5.1f} left'
                                 f'  speed {ov:.2f}  size {s.x:.1f} x {s.y:.1f} x {s.z:.1f} m'))
        prev = cur
        out.append(f'real objects within {a.radius:.0f} m: {len(rows)}')
        out += [r for _, r in sorted(rows)]
    text = '\n'.join(out) + '\n'
    print(text)
    if a.out:
        open(a.out, 'w').write(text)


if __name__ == '__main__':
    main()
