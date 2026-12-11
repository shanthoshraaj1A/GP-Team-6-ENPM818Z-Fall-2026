"""GP4 Task 5: the tuning numbers in the report.

    cd ads_pipeline
    python3 -m tools.gp4_tuning --results ../results/gp4 --out ../results/gp4/tuning.txt

Needs analysis_ekf.json, timeline_ekf.csv and timeline_truth.csv from
tools/gp4_analysis.py.

1. Lookahead, offline: bicycle_sim.track on test_data/curve.npz (the
   page's reference: 0.195 / 0.458 / 0.821 m max cross-track at 3 / 5 /
   8 m). Then the same drive with the pose that Pure Pursuit sees off by
   noise the size of the EKF's error (each axis: first-order noise with a
   0.5 s time constant, sigma = the EKF's RMSE / sqrt(2) from
   analysis_ekf.json; 5 seeds), to show what a short lookahead does with a
   noisy pose. The noise model is a stand-in, not the EKF itself.
2. PID: the cruise speed and throttle against the 8 m/s target in both
   runs, and the PID terms that hold the car there.
3. lookahead_s: for the prediction horizons gp4_analysis recomputed, how
   long the tracks made the moving car (> 1 m/s) slow down or stop
   (an object within obstacle_distance, 15 m) with and without a real
   object within 2 m of the path ahead (CARLA's ground truth), and how
   long a real object was there with no reaction.
"""
import argparse
import csv
import json
import math
import os

import numpy as np
import yaml

from ads_pipeline import bicycle_sim as bs
from ads_pipeline.controller_core import PIDController, pure_pursuit_steer, to_vehicle_cmd


def noisy_track(path, lookahead, sigma, seed, v_target=8.0, L=2.875, max_steer=0.7,
                gains=(0.5, 0.05, 0.1, 2.0), dt=0.05, t_max=120.0, tau=0.5):
    """bicycle_sim.track with the pose given to Pure Pursuit off by noise."""
    rng = np.random.default_rng(seed)
    x, y = path[0]
    theta = math.atan2(path[1, 1] - path[0, 1], path[1, 0] - path[0, 0])
    v, delta, acc = 0.0, 0.0, 0.0
    pid = PIDController(*gains)
    a = math.exp(-dt / tau)
    n = np.zeros(2)
    ctes, steers, t = [], [], 0.0
    while t < t_max:
        n = a * n + math.sqrt(1 - a * a) * sigma * rng.standard_normal(2)
        d_cmd = pure_pursuit_steer(path, (x + n[0], y + n[1]), theta, lookahead, L)
        u = pid.compute(v_target, v, dt)
        thr, steer, brk = to_vehicle_cmd(d_cmd, u, max_steer, 0.75, 1.0)
        steers.append(steer)
        delta += (steer * max_steer - delta) * dt / bs.STEER_TAU
        acc += ((thr * bs.ACC_PER_THROTTLE - brk * bs.DEC_PER_BRAKE) - acc) * dt / bs.ACC_TAU
        x, y, theta, v = bs.bicycle_step(x, y, theta, v, delta, acc, dt, L)
        ctes.append(bs.cross_track(path, x, y))
        t += dt
        if math.hypot(x - path[-1, 0], y - path[-1, 1]) < 2.0:
            break
    return max(ctes), float(np.mean(ctes)), float(np.std(np.diff(steers)))


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='../results/gp4')
    ap.add_argument('--out', default='../results/gp4/tuning.txt')
    ap.add_argument('--config-dir', default='config')
    a = ap.parse_args()
    out = []

    # 1. Lookahead.
    c = np.load('test_data/curve.npz')
    path = np.c_[c['x'], c['y']]
    ref = {3.0: 0.195, 5.0: 0.458, 8.0: 0.821}
    out.append('1. Lookahead, offline (bicycle_sim.track, test_data/curve.npz, 8 m/s)')
    for ld in (3.0, 4.0, 5.0, 6.0, 8.0):
        r = bs.track(path, v_target=8.0, lookahead=ld)
        out.append(f'   lookahead {ld:.0f} m: max cross-track {r["max_cross_track"]:.3f} m '
                   f'(page reference {ref.get(ld, "-")}), mean {r["mean_cross_track"]:.3f} m, '
                   f'{r["time_s"]:.1f} s')
    ekf = json.load(open(os.path.join(a.results, 'analysis_ekf.json')))
    sigma = ekf['ekf_error_m']['rmse'] / math.sqrt(2.0)
    out.append(f'   with pose noise (sigma {sigma:.2f} m per axis, 0.5 s time constant, 5 seeds):')
    for ld in (3.0, 5.0, 8.0):
        res = np.array([noisy_track(path, ld, sigma, s) for s in range(5)])
        out.append(f'   lookahead {ld:.0f} m: max cross-track {res[:, 0].mean():.3f} m, '
                   f'mean {res[:, 1].mean():.3f} m, steering-command change per step '
                   f'(std) {res[:, 2].mean():.4f}')
    cp = yaml.safe_load(open(os.path.join(a.config_dir, 'controller_config.yaml')))
    cp = cp['controller_node']['ros__parameters']
    out.append(f'   in CARLA the lookahead is max({cp["lookahead_distance"]} m, '
               f'{cp["lookahead_time"]} s x speed): {max(cp["lookahead_distance"], cp["lookahead_time"] * 7.5):.1f} m at 7.5 m/s')

    # 2. PID.
    kp, ki, kd, lim = cp['pid_kp'], cp['pid_ki'], cp['pid_kd'], cp['pid_windup_limit']
    out.append('')
    out.append(f'2. PID (Kp {kp}, Ki {ki}, Kd {kd}, windup limit {lim})')
    for name in ('ekf', 'truth'):
        rows = load(os.path.join(a.results, f'timeline_{name}.csv'))
        cruise = []
        for i in range(40, len(rows)):
            w = rows[i - 40:i + 1]                         # the last 2 s
            if all(r['state'] == 'LANE_FOLLOW' and r['target'] == 8.0 and r['v'] > 6.0
                   for r in w) and max(r['v'] for r in w) - min(r['v'] for r in w) < 0.1:
                cruise.append(rows[i])
        v = np.array([r['v'] for r in cruise])
        thr = np.array([r['throttle'] for r in cruise])
        e = 8.0 - np.median(v)
        out.append(f'   {name}: {len(cruise) * 0.05:.1f} s of steady cruise at target 8.0 m/s: '
                   f'median speed {np.median(v):.2f} m/s (error {e:.2f} m/s), '
                   f'median throttle {np.median(thr):.3f}; max speed of the run '
                   f'{max(r["v"] for r in rows):.2f} m/s')
        out.append(f'      Kp x error = {kp * e:.3f}; Ki x windup limit = {ki * lim:.3f}; '
                   f'sum {kp * e + ki * lim:.3f} (the integral is at its limit)')

    # 3. lookahead_s.
    out.append('')
    out.append('3. lookahead_s: seconds while moving (> 1 m/s) after the first path')
    out.append('   (react: tracks put an object within 15 m ahead; real: CARLA has an object'
               ' within 2 m of the path, 15 m ahead)')
    cols = [('ahead_v1_p1', 'vehicles 1 s, pedestrians 1 s'),
            ('ahead_v2_p1', 'vehicles 2 s, pedestrians 1 s (used)'),
            ('ahead_v3_p1', 'vehicles 3 s, pedestrians 1 s'),
            ('ahead_v2_p2', 'vehicles 2 s, pedestrians 2 s')]
    for name in ('ekf', 'truth'):
        rows = [r for r in load(os.path.join(a.results, f'timeline_{name}.csv'))
                if r['v'] > 1.0 and r['path_seen'] == 1.0]
        out.append(f'   {name} ({len(rows) * 0.05:.1f} s moving):')
        for col, label in cols:
            react = [r[col] <= 15.0 for r in rows]
            real = [r['gt_dist'] <= 15.0 for r in rows]
            both = sum(x and y for x, y in zip(react, real)) * 0.05
            false = sum(x and not y for x, y in zip(react, real)) * 0.05
            miss = sum(y and not x for x, y in zip(react, real)) * 0.05
            out.append(f'      {label:<38} react with real object {both:5.2f} s, '
                       f'react with none {false:5.2f} s, real object but no reaction {miss:5.2f} s')

    text = '\n'.join(out) + '\n'
    print(text)
    open(a.out, 'w').write(text)


if __name__ == '__main__':
    main()
