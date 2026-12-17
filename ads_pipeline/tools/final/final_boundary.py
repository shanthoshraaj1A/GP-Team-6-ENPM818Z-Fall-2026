"""Final Report: the failure boundary, from the boundary runs' files.

    cd ads_pipeline
    python3 -m tools.final.final_boundary --results ../results/final \
        --given crossing_1 crossing_2 --prefix crossing_tta --actor crossing_ped --given-value 4.0

The value of a boundary run is in its name: crossing_tta2p5_2 is tta_s 2.5,
second run. A run FAILS when evaluate_run counts a pedestrian hit or a
collision. For every run: the value, the walker's trigger (the car's distance
to the crossing point and its speed, from the scenario log), the closest
approach and the lowest speed within 15 m (scenario report), whether and how far
from the walker the car stopped (events_<run>.txt), and the outcome. Writes
boundary.txt and boundary.tex, with the last value that worked and the first
that failed, coming down from the given value. A lower value can pass again
without the car reacting: check its lowest speed within 15 m.
"""
import argparse
import json
import os
import re


def value_of(name, prefix):
    m = re.match(re.escape(prefix) + r'([0-9p]+)(?:_(\d+))?$', name)
    return (float(m.group(1).replace('p', '.')), int(m.group(2) or 1)) if m else None


def row(results, name, actor, value, rep):
    met = json.load(open(os.path.join(results, f'{name}_metrics.json')))
    log = json.load(open(os.path.join(results, f'{name}.json')))
    trig = next((e for e in log['events'] if e['what'] == 'walker triggered' and e.get('name') == actor), None)
    text = open(os.path.join(results, f'{name}_report.txt')).read()
    m = re.search(re.escape(actor) + r' \(id \d+\): closest ([\d.]+) m at ([\d.]+) s, your car at ([\d.]+) m/s; '
                  r'lowest speed while within 15 m: (\S+)', text)
    ev = open(os.path.join(results, f'events_{name}.txt')).read() \
        if os.path.exists(os.path.join(results, f'events_{name}.txt')) else ''
    st = re.search(r'car stopped at ([\d.]+) s, ([\d.]+) m from it', ev)
    fail = met['pedestrian_hits'] > 0 or met['collisions'] > 0
    return dict(run=name, value=value, rep=rep, ped=met['pedestrian_hits'], col=met['collisions'],
                trig_m=trig['ego_to_crossing_m'] if trig else None,
                trig_v=trig['ego_speed'] if trig else None,
                closest=float(m.group(1)) if m else None, closest_v=float(m.group(3)) if m else None,
                low15=m.group(4) if m else None,
                stop=float(st.group(2)) if st else None, fail=fail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='../results/final')
    ap.add_argument('--prefix', default='crossing_tta')
    ap.add_argument('--actor', default='crossing_ped')
    ap.add_argument('--given', nargs='*', default=['crossing_1', 'crossing_2'])
    ap.add_argument('--given-value', type=float, default=4.0)
    a = ap.parse_args()
    rows = [row(a.results, n, a.actor, a.given_value, i + 1) for i, n in enumerate(a.given)
            if os.path.exists(os.path.join(a.results, f'{n}_metrics.json'))]
    for f in sorted(os.listdir(a.results)):
        if f.startswith(a.prefix) and f.endswith('_metrics.json'):
            name = f[:-len('_metrics.json')]
            v = value_of(name, a.prefix)
            if v:
                rows.append(row(a.results, name, a.actor, *v))
    rows.sort(key=lambda r: (-r['value'], r['rep']))
    lines = [f'failure boundary: {a.prefix} (one number of final_scenario_hard.py); '
             'a run fails on a pedestrian hit or a collision (evaluate_run)']
    for r in rows:
        stopped = 'no' if r['stop'] is None else '%.1f m from the walker' % r['stop']
        lines.append(f'{r["value"]:4.1f} s  {r["run"]:<20} trigger at {r["trig_m"]} m, {r["trig_v"]} m/s; '
                     f'closest {r["closest"]} m at {r["closest_v"]} m/s; lowest within 15 m {r["low15"]}; '
                     f'stopped {stopped}; '
                     f'pedestrian hits {r["ped"]}, collisions {r["col"]} -> {"FAIL" if r["fail"] else "ok"}')
    values = sorted({r['value'] for r in rows}, reverse=True)
    ok = [v for v in values if not any(r['fail'] for r in rows if r['value'] == v)]
    bad = [v for v in values if any(r['fail'] for r in rows if r['value'] == v)]
    # Coming down from the given value: the first value with a failing run, and
    # the lowest value above it whose runs all passed. Values below it can pass
    # again (the walker starts so late that the car is past first).
    first_bad = max(bad) if bad else None
    above = [v for v in ok if first_bad is None or v > first_bad]
    last_ok = min(above) if above else None
    lines.append(f'last value that worked: {last_ok}; first value that failed: {first_bad}')
    below = [v for v in ok if first_bad is not None and v < first_bad]
    if below:
        lines.append('values below the first failure with no hit: ' + ', '.join(str(v) for v in below)
                     + ' (see the lowest speed within 15 m: did the car slow down at all?)')
    if first_bad is not None:
        n = sum(1 for r in rows if r['value'] == first_bad)
        k = sum(1 for r in rows if r['value'] == first_bad and r['fail'])
        lines.append(f'first failing value {first_bad}: failed in {k} of {n} runs')
    open(os.path.join(a.results, 'boundary.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    tex = ['% from boundary.txt (tools/final/final_boundary.py)',
           r'\begin{tabular}{@{}r l r r r r r r r l@{}}', r'\toprule',
           r'tta (s) & Run & \multicolumn{2}{c}{At the trigger} & \multicolumn{2}{c}{Closest} & Lowest speed & Stop gap & Ped. & Result \\',
           r' & & (m) & (m/s) & (m) & (m/s) & within 15 m (m/s) & (m) & hits & \\',
           r'\midrule']
    for r in rows:
        gap = '--' if r['stop'] is None else '%.1f' % r['stop']
        closest = '--' if r['closest'] is None else '%.2f' % r['closest']
        cv = '--' if r['closest_v'] is None else '%.2f' % r['closest_v']
        low = (r['low15'] or '--').replace('m/s', '').strip()
        tex.append(f'{r["value"]:.1f} & {r["run"].replace("_", chr(92) + "_")} & {r["trig_m"]} & {r["trig_v"]} & '
                   f'{closest} & {cv} & {low} & {gap} & {r["ped"]} & '
                   f'{"fail" if r["fail"] else "ok"} \\\\')
    tex += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(a.results, 'boundary.tex'), 'w').write('\n'.join(tex) + '\n')


if __name__ == '__main__':
    main()
