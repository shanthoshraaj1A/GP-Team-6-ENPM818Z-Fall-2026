"""GP4 Task 5: the report's figure, from gp4_analysis's timelines.

    cd ads_pipeline
    python3 -m tools.gp4_plot --results ../results/gp4 --out ../results/gp4/speed_states.png

Two panels on one time axis, the EKF run above the true-pose run. Each
panel has the car's true speed and the behavior node's target speed, with
two thin strips under it: the behavior state and the light ahead. --mark
draws a line at a time of the EKF run (the failure in the report).
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
SPEED, TARGET = INK, '#8c8c8c'
STATE = {'LANE_FOLLOW': '#e3e3e3', 'STOP': '#257de0',
         'EMERGENCY_STOP': '#f47230', 'OBSTACLE_AVOIDANCE': '#00b894'}
LIGHT = {'Red': '#dc3c3d', 'Yellow': '#fbb315', 'Green': '#0aac23'}
DT = 0.05

plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'axes.edgecolor': '#b3b3b3',
                     'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.labelcolor': INK, 'text.color': INK})


def spans(rows, key):
    out, start = [], 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i][key] != rows[start][key]:
            out.append((float(rows[start]['t']), float(rows[i - 1]['t']) + DT, rows[start][key]))
            start = i
    return out


def strip(ax, rows, key, colors, label):
    for s, e, v in spans(rows, key):
        ax.axvspan(s, e, color=colors.get(v, 'white'), lw=0)
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(axis='x', length=0)
    ax.text(-0.008, 0.5, label, transform=ax.transAxes, ha='right', va='center',
            fontsize=7, color=INK2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='../results/gp4')
    ap.add_argument('--out', default='../results/gp4/speed_states.png')
    ap.add_argument('--mark', type=float, default=107.65)
    a = ap.parse_args()

    fig = plt.figure(figsize=(7.2, 4.5))
    gs = fig.add_gridspec(7, 1, height_ratios=[1, 0.085, 0.085, 0.3, 1, 0.085, 0.085],
                          hspace=0.12, left=0.075, right=0.99, top=0.86, bottom=0.09)
    first = None
    for k, (name, title) in enumerate((('ekf', 'EKF pose'), ('truth', 'True pose'))):
        ax = fig.add_subplot(gs[4 * k], sharex=first)
        st = fig.add_subplot(gs[4 * k + 1], sharex=ax)
        li = fig.add_subplot(gs[4 * k + 2], sharex=ax)
        first = first or ax
        rows = list(csv.DictReader(open(os.path.join(a.results, f'timeline_{name}.csv'))))
        t = [float(r['t']) for r in rows]
        ax.plot(t, [float(r['target']) for r in rows], color=TARGET, lw=0.9, ls=(0, (4, 2)))
        ax.plot(t, [float(r['v']) for r in rows], color=SPEED, lw=1.3)
        ax.set_ylim(0, 9)
        ax.set_yticks([0, 2, 4, 6, 8])
        ax.set_ylabel('speed (m/s)')
        ax.grid(axis='y', color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis='x', labelbottom=False, length=0)
        arrived = json.load(open(os.path.join(a.results, f'metrics_{name}.json')))['duration_s']
        ax.set_title(f'{title}: arrived at {arrived:.2f} s', loc='left', fontsize=8.5,
                     fontweight='bold', pad=3)
        strip(st, rows, 'state', STATE, 'state')
        strip(li, rows, 'light', LIGHT, 'light')
        st.tick_params(axis='x', labelbottom=False)
        li.tick_params(axis='x', labelbottom=(k == 1), length=(3 if k == 1 else 0))
        if name == 'ekf' and a.mark:
            for x in (ax, st, li):
                x.axvline(a.mark, color=INK, lw=0.8, ls=(0, (1, 1.2)))
            ax.annotate(f'{a.mark:.2f} s: failure (Section 3)', xy=(a.mark, 8.6),
                        xytext=(a.mark + 1.5, 8.6), va='center', fontsize=7, color=INK,
                        bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none'))
    first.set_xlim(-1, 173)
    li.set_xlabel('time from the first tick (s)')

    lines = [plt.Line2D([], [], color=SPEED, lw=1.3, label='true speed'),
             plt.Line2D([], [], color=TARGET, lw=0.9, ls=(0, (4, 2)), label='target speed')]
    states = [Patch(color=c, label=s) for s, c in STATE.items()]
    lights = [Patch(color=c, label=f'{s.lower()} light') for s, c in LIGHT.items()]
    common = dict(frameon=False, fontsize=7, handlelength=1.6, handleheight=0.9,
                  columnspacing=1.3, handletextpad=0.5, borderaxespad=0)
    fig.legend(handles=lines + states, loc='upper center', bbox_to_anchor=(0.53, 0.995),
               ncol=6, **common)
    fig.legend(handles=lights, loc='upper center', bbox_to_anchor=(0.53, 0.945),
               ncol=3, **common)
    fig.savefig(a.out, dpi=300)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
