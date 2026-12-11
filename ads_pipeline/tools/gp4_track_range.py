"""GP4 Task 5: how far ahead the tracker reports the cars in our lane.

    cd ads_pipeline
    python3 -m tools.gp4_track_range --out ../results/gp4/track_range.txt \
        $HOME/gp4_data/run_ekf $HOME/gp4_data/run_truth

For every tick: the real vehicles (CARLA's ground truth) in our lane ahead
(more than 2.5 m ahead of the car's center, within 2 m to either side, car
frame), and whether a 'vehicle' track lies within 4 m of each. Counted in
10 m bins, for all ticks and for the ticks the car moved (> 1 m/s). Also
the distances at which vehicle tracks ahead appear at all.
"""
import argparse
import math

import numpy as np

from tools import bag_io

BINS = [(0, 10), (10, 20), (20, 30), (30, 40)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bags', nargs='+')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    out = []
    for bag in a.bags:
        d = bag_io.read(bag, ['/ground_truth/ego', '/perception/tracks', '/ground_truth/objects'])
        ego = {round(t, 3): m for t, m in d['/ground_truth/ego']}
        gts = {round(t, 3): m for t, m in d['/ground_truth/objects']}
        rng = []
        seen = {(b, mv): [0, 0] for b in BINS for mv in (False, True)}
        for t, m in d['/perception/tracks']:
            e, g = ego.get(round(t, 3)), gts.get(round(t, 3))
            if e is None or g is None:
                continue
            cx, cy = e.pose.pose.position.x, e.pose.pose.position.y
            q = e.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            c, s = math.cos(yaw), math.sin(yaw)
            moving = math.hypot(e.twist.twist.linear.x, e.twist.twist.linear.y) > 1.0

            def frame(px, py):
                dx, dy = px - cx, py - cy
                return c * dx + s * dy, -s * dx + c * dy
            tr = []
            for o in m.objects:
                fx, fy = frame(o.position.x, o.position.y)
                if o.class_id == 'vehicle':
                    tr.append((fx, fy))
                    if fx > 0:
                        rng.append(fx)
            for o in g.detections:
                if not o.results or o.results[0].hypothesis.class_id != 'vehicle':
                    continue
                fx, fy = frame(o.bbox.center.position.x, o.bbox.center.position.y)
                if fx <= 2.5 or abs(fy) > 2.0:
                    continue
                hit = any(math.hypot(fx - x, fy - y) < 4.0 for x, y in tr)
                for b in BINS:
                    if b[0] <= fx < b[1]:
                        for mv in (False, True):
                            if mv and not moving:
                                continue
                            seen[(b, mv)][1] += 1
                            seen[(b, mv)][0] += hit
        r = np.array(rng)
        name = bag.rstrip('/').split('/')[-1]
        out.append(f'{name}: vehicle tracks ahead of the car: {len(r)}, median {np.median(r):.1f} m, '
                   f'90th percentile {np.percentile(r, 90):.1f} m, max {r.max():.1f} m')
        for b in BINS:
            k, n = seen[(b, False)]
            km, nm = seen[(b, True)]
            pa = f'{100.0 * k / n:.0f}%' if n else '-'
            pm = f'{100.0 * km / nm:.0f}%' if nm else '-'
            out.append(f'   real vehicles in our lane {b[0]:2d}-{b[1]:2d} m ahead: all ticks {n:5d}, '
                       f'tracked {k:5d} ({pa}); car moving {nm:5d}, tracked {km:5d} ({pm})')
    text = '\n'.join(out) + '\n'
    print(text)
    if a.out:
        open(a.out, 'w').write(text)


if __name__ == '__main__':
    main()
