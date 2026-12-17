"""Final Report figures, from final_events' timelines and the scenario logs.

    cd ads_pipeline
    python3 -m tools.final.final_plot --results ../results/final

fig_<scenario>.png: one panel per run of the scenario: the car's true speed,
the behavior node's target speed, the behavior state as a strip under it,
and a dotted line at each scripted event of the log (sim time, the log clock).
fig_rain.png: left, speed of the rain runs and the baseline over the time
from the first tick; right, detector and tracker hits on vehicles in view,
by distance, from perception.json.
fig_failure.png: the failing boundary run beside a passing run of the same
value, around the walker's start: speed, and per tick whether the detector,
fusion and the tracker published anything, and the behavior state.
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
STATE = {'LANE_FOLLOW': '#e3e3e3', 'STOP': '#257de0',
         'EMERGENCY_STOP': '#f47230', 'OBSTACLE_AVOIDANCE': '#00b894'}
RUNS = ['#257de0', '#f47230', '#00b894']
SHORT = {'walker triggered': 'triggered', 'walker starts to cross': 'starts',
         'walker reached the far side': 'far side', 'red-light runner released': 'runner released'}
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'axes.edgecolor': '#b3b3b3',
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})


def timeline(results, name):
    rows = list(csv.DictReader(open(os.path.join(results, f'timeline_{name}.csv'))))
    return rows, [float(r['t']) for r in rows]


def style(ax):
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def strip(ax, rows, t):
    start = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i]['state'] != rows[start]['state']:
            ax.axvspan(t[start], t[i - 1] + 0.05, color=STATE.get(rows[start]['state'], 'white'), lw=0)
            start = i
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.text(-0.01, 0.5, 'state', transform=ax.transAxes, ha='right', va='center', fontsize=7, color=INK2)


def scenario_figure(results, scenario, names, out, xlim):
    fig = plt.figure(figsize=(7.2, 1.0 + 1.75 * len(names)))
    ratios = []
    for i in range(len(names)):
        ratios += [1, 0.09] + ([0.32] if i < len(names) - 1 else [])
    gs = fig.add_gridspec(len(ratios), 1, height_ratios=ratios, hspace=0.1,
                          left=0.08, right=0.99, top=1 - 0.55 / fig.get_figheight(), bottom=0.5 / fig.get_figheight())
    row, first = 0, None
    for name in names:
        rows, t = timeline(results, name)
        log = json.load(open(os.path.join(results, f'{name}.json')))
        metrics = json.load(open(os.path.join(results, f'{name}_metrics.json')))
        ax = fig.add_subplot(gs[row], sharex=first)
        st = fig.add_subplot(gs[row + 1], sharex=ax)
        first = first or ax
        row += 3
        ax.plot(t, [float(r['target']) for r in rows], color='#8c8c8c', lw=0.9, ls=(0, (4, 2)))
        ax.plot(t, [float(r['v']) for r in rows], color=INK, lw=1.3)
        ax.set_ylim(0, 9.5)
        ax.set_yticks([0, 4, 8])
        ax.set_ylabel('m/s')
        style(ax)
        ax.tick_params(axis='x', labelbottom=False, length=0)
        ax.set_title(f'{name}: arrived after {metrics["duration_s"]:.2f} s, collisions '
                     f'{metrics["collisions"]}, pedestrian hits {metrics["pedestrian_hits"]}',
                     loc='left', fontsize=8.5, fontweight='bold', pad=3)
        strip(st, rows, t)
        st.tick_params(axis='x', labelbottom=(name == names[-1]))
        # One label per group of events less than 0.5 s apart, staggered in height.
        evs = [e for e in log['events'] if e['what'] in SHORT]
        groups = []
        for e in evs:
            for x in (ax, st):
                x.axvline(e['sim_t'], color=INK, lw=0.7, ls=(0, (1, 1.5)))
            tag = SHORT[e['what']] + (f' {e["name"]}' if scenario == 'intersection' and 'name' in e
                                      and e['what'] != 'red-light runner released' else '')
            if groups and e['sim_t'] - groups[-1][0] < 0.5:
                groups[-1][1].append(tag)
            else:
                groups.append((e['sim_t'], [tag]))
        for n, (t_ev, tags) in enumerate(groups):
            ax.text(t_ev + 0.25, 9.35 - 1.0 * (n % 3), ', '.join(tags), fontsize=6.5, va='top',
                    bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.85))
        if name != names[-1]:
            st.tick_params(axis='x', length=0)
    if xlim:
        first.set_xlim(*xlim)
    st.set_xlabel('sim time (s), the clock of the scenario log')
    handles = [plt.Line2D([], [], color=INK, lw=1.3, label='true speed'),
               plt.Line2D([], [], color='#8c8c8c', lw=0.9, ls=(0, (4, 2)), label='target speed'),
               plt.Line2D([], [], color=INK, lw=0.7, ls=(0, (1, 1.5)), label='scripted event')]
    handles += [Patch(color=c, label=s) for s, c in STATE.items()]
    fig.legend(handles=handles, loc='upper center', ncol=7, frameon=False, fontsize=6.5,
               handlelength=1.6, columnspacing=1.0, bbox_to_anchor=(0.53, 1.0))
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print('wrote', out)


def rain_figure(results, names, out):
    perc = json.load(open(os.path.join(results, 'perception.json')))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for c, name in zip(RUNS, names):
        rows, t = timeline(results, name)
        a1.plot([x - t[0] for x in t], [float(r['v']) for r in rows], color=c, lw=1.2, label=name)
    a1.set_ylim(0, 9)
    a1.set_xlim(-2, 76)
    a1.set_ylabel('true speed (m/s)')
    a1.set_xlabel('time from the first tick (s)')
    style(a1)
    a1.legend(frameon=False, fontsize=7, loc='lower right')
    bins = ['0-10', '10-20', '20-40']
    width = 0.8 / len(names)
    for i, (c, name) in enumerate(zip(RUNS, names)):
        for j, b in enumerate(bins):
            n, box, trk = perc.get(name, {}).get(f'vehicle {b}', [0, 0, 0])
            if not n:
                continue
            x = j + (i - (len(names) - 1) / 2) * width
            a2.bar(x, 100 * box / n, width * 0.9, color=c, lw=0)
            a2.plot([x - width * 0.4, x + width * 0.4], [100 * trk / n] * 2, color=INK, lw=1.4)
    a2.set_xticks(range(len(bins)))
    a2.set_xticklabels([f'{b} m' for b in bins])
    a2.set_ylim(0, 100)
    a2.set_ylabel('vehicles in view (%)')
    style(a2)
    a2.legend(handles=[Patch(color='#b3b3b3', label='detector box (bar)'),
                       plt.Line2D([], [], color=INK, lw=1.4, label='track (line)')],
              frameon=False, fontsize=7, loc='upper right')
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print('wrote', out)


def presence(ax, rows, t, key, color, label):
    """A strip: colored where the message of that tick had at least one item."""
    for i, r in enumerate(rows):
        if r[key] not in ('', '0'):
            ax.axvspan(t[i], t[i] + 0.05, color=color, lw=0)
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(axis='x', length=0, labelbottom=False)
    ax.text(-0.012, 0.5, label, transform=ax.transAxes, ha='right', va='center', fontsize=6.5, color=INK2)


def failure_figure(results, runs, out, before=1.5, after=5.0):
    """One column per run, time from 'walker starts to cross': speed and target,
    then strips for a detector box, a fused object and a track in that tick's
    message (any object), and the behavior state. A red line at the first
    collision of events_<run>.txt."""
    import re
    fig = plt.figure(figsize=(7.2, 3.6))
    gs = fig.add_gridspec(5, len(runs), height_ratios=[1, 0.09, 0.09, 0.09, 0.09], hspace=0.12, wspace=0.2,
                          left=0.115, right=0.99, top=0.83, bottom=0.13)
    for c, name in enumerate(runs):
        rows, t = timeline(results, name)
        log = json.load(open(os.path.join(results, f'{name}.json')))
        t0 = next(e['sim_t'] for e in log['events'] if e['what'] == 'walker starts to cross')
        keep = [i for i, x in enumerate(t) if t0 - before <= x <= t0 + after]
        rows, t = [rows[i] for i in keep], [t[i] - t0 for i in keep]
        ev = open(os.path.join(results, f'events_{name}.txt')).read()
        hit = re.search(r'collisions \(CARLA sensor, scored drive\): \d+\n\s+([\d.]+) s', ev)
        metrics = json.load(open(os.path.join(results, f'{name}_metrics.json')))
        ax = fig.add_subplot(gs[0, c])
        ax.plot(t, [float(r['target']) for r in rows], color='#8c8c8c', lw=0.9, ls=(0, (4, 2)))
        ax.plot(t, [float(r['v']) for r in rows], color=INK, lw=1.3)
        ax.set_ylim(0, 9.5)
        ax.set_yticks([0, 4, 8])
        ax.set_xlim(-before, after)
        if c == 0:
            ax.set_ylabel('m/s')
        style(ax)
        ax.tick_params(axis='x', labelbottom=False, length=0)
        ax.set_title(f'{name}: pedestrian hits {metrics["pedestrian_hits"]}', loc='left', fontsize=8.5,
                     fontweight='bold', pad=3)
        axes = [ax]
        for k, (key, color, label) in enumerate((('boxes', '#6a4ce2', 'box'), ('fused', '#257de0', 'fused'),
                                                 ('tracks', '#008a17', 'track'))):
            sx = fig.add_subplot(gs[1 + k, c], sharex=ax)
            presence(sx, rows, t, key, color, label if c == 0 else '')
            axes.append(sx)
        st = fig.add_subplot(gs[4, c], sharex=ax)
        strip(st, rows, t)
        if c:
            st.texts[-1].set_text('')
        st.set_xlabel('s from "walker starts to cross"')
        axes.append(st)
        for x in axes:
            x.axvline(0, color=INK, lw=0.7, ls=(0, (1, 1.5)))
            if hit:
                x.axvline(float(hit.group(1)) - t0, color='#dc3c3d', lw=1.0)
        if hit:
            ax.text(float(hit.group(1)) - t0 + 0.08, 9.2, 'first contact', fontsize=6.5, va='top', color=INK)
    handles = [plt.Line2D([], [], color=INK, lw=1.3, label='true speed'),
               plt.Line2D([], [], color='#8c8c8c', lw=0.9, ls=(0, (4, 2)), label='target speed'),
               Patch(color='#6a4ce2', label='detector box'), Patch(color='#257de0', label='fused object'),
               Patch(color='#008a17', label='track')]
    handles += [Patch(color=STATE[k], label=k) for k in ('LANE_FOLLOW', 'EMERGENCY_STOP', 'OBSTACLE_AVOIDANCE')]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, fontsize=6.5,
               handlelength=1.6, columnspacing=1.0, bbox_to_anchor=(0.55, 1.0))
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print('wrote', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='../results/final')
    ap.add_argument('--failure', nargs='*', default=['crossing_tta3', 'crossing_tta3_2'],
                    help='runs of fig_failure.png: the failing run and a passing run of the same value')
    a = ap.parse_args()
    logs = {os.path.basename(p)[:-5]: json.load(open(p))
            for p in glob.glob(os.path.join(a.results, '*.json'))
            if not p.endswith(('_metrics.json', 'perception.json'))}
    for sc in ('crossing', 'intersection'):
        names = sorted(n for n, lg in logs.items() if lg.get('scenario') == sc and n.startswith(sc + '_')
                       and n[len(sc) + 1:].isdigit())
        if names:
            scenario_figure(a.results, sc, names, os.path.join(a.results, f'fig_{sc}.png'),
                            {'crossing': (0, 36), 'intersection': (0, 76)}[sc])
    rain = sorted(n for n, lg in logs.items() if lg.get('scenario') == 'rain' and n[5:].isdigit())
    if os.path.exists(os.path.join(a.results, 'timeline_rain_baseline.csv')):
        rain.append('rain_baseline')
    if rain:
        rain_figure(a.results, rain, os.path.join(a.results, 'fig_rain.png'))
    if a.failure and all(os.path.exists(os.path.join(a.results, f'timeline_{n}.csv')) for n in a.failure):
        failure_figure(a.results, a.failure, os.path.join(a.results, 'fig_failure.png'))


if __name__ == '__main__':
    main()
