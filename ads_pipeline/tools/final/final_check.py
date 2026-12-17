"""Final Report: check the page's checklist and the rubric's data items against the files.

    cd ads_pipeline
    python3 -m tools.final.final_check --results ../results/final --data $HOME/final_data

Prints PASS / FAIL / TODO for each item and writes ../results/final/check.txt.
TODO marks what only you can do (write the report, tag, Canvas, peer evaluation).
"""
import argparse
import difflib
import glob
import json
import os
import re
import subprocess

SCEN = {'intersection': ['red-light runner released', 'walker triggered'],
        'crossing': ['walker triggered'], 'rain': []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='../results/final')
    ap.add_argument('--data', default=os.path.expanduser('~/final_data'))
    ap.add_argument('--course', default=os.path.expanduser('~/enpm818z_ws/src/enpm818z-fall-2026-carla-ros'))
    ap.add_argument('--repo', default='..')
    a = ap.parse_args()
    R = a.results
    out = []

    def item(ok, text):
        out.append(f'{"PASS" if ok is True else "FAIL" if ok is False else "TODO"}  {text}')

    # --- Runs and data (20) ---------------------------------------------------
    for sc in SCEN:
        runs = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(R, f'{sc}_[0-9].json')))
        item(len(runs) >= 2, f'{sc}: at least two runs ({", ".join(runs) or "none"})')
        for r in runs:
            files = [f'{r}_metrics.json', f'{r}.json', f'{r}_report.txt']
            miss = [f for f in files if not os.path.exists(os.path.join(R, f))]
            item(not miss, f'{r}: metrics JSON, scenario log, scenario report' + (f' (missing {miss})' if miss else ''))
            log = json.load(open(os.path.join(R, f'{r}.json')))
            whats = [e['what'] for e in log['events']]
            ns = [e for e in log['events'] if 'NOT spawned' in json.dumps(e)]
            item(not ns, f'{r}: every scenario actor spawned')
            for need in SCEN[sc]:
                item(need in whats, f'{r}: log has "{need}"')
            if sc == 'rain':
                w = log.get('weather', {})
                item(w.get('precipitation') == 100.0 and w.get('fog_density') == 40.0,
                     f'{r}: rain weather read back from CARLA ({w})')
            m = json.load(open(os.path.join(R, f'{r}_metrics.json')))
            lg = os.path.join(R, 'logs', f'{r}.log')
            to = re.search(r'Lock step: (\d+) timeouts in (\d+) ticks', open(lg).read()) if os.path.exists(lg) else None
            dur = {'intersection': 150, 'crossing': 100, 'rain': 150}[sc]
            item(bool(to) and int(to.group(2)) == dur * 20,
                 f'{r}: ran its full {dur} s ({to.group(0) if to else "no lock-step line"}); arrived after '
                 f'{m["duration_s"]:.2f} s, completion {m["route_completion"]:.3f}')
    base = [f for f in ('rain_baseline_metrics.json', 'rain_baseline_report.txt') if not os.path.exists(os.path.join(R, f))]
    item(not base, 'rain baseline: metrics JSON and scenario report' + (f' (missing {base})' if base else ''))
    rain_t = [os.path.getmtime(os.path.join(a.data, f'{r}.log')) for r in ('rain_1', 'rain_2')
              if os.path.exists(os.path.join(a.data, f'{r}.log'))]
    bt = os.path.join(a.data, 'rain_baseline.log')
    item(os.path.exists(bt) and all(os.path.getmtime(bt) < t for t in rain_t),
         'rain baseline ran before any rain run (and every run on a freshly started CARLA)')
    tables = [p for p in glob.glob(os.path.join(R, '*.tex'))]
    item(bool(tables), f'tables generated from the files: {", ".join(os.path.basename(t) for t in tables) or "none yet"}')

    # --- Failure boundary --------------------------------------------------------
    hard = os.path.join(R, 'final_scenario_hard.py')
    if os.path.exists(hard):
        orig = open(os.path.join(a.course, 'final_report', 'final_scenario.py')).read().splitlines()
        new = open(hard).read().splitlines()
        diff = [l for l in difflib.unified_diff(orig, new, lineterm='', n=0)
                if l[:1] in '+-' and not l.startswith(('+++', '---'))]
        item(len(diff) == 2, f'final_scenario_hard.py differs from the course script in one line: {diff}')
    else:
        item(False, 'final_scenario_hard.py (the step-4 copy) in results/final')
    bruns = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(R, '*_tta*.json'))
                   if not p.endswith('_metrics.json'))
    for r in bruns:
        miss = [f for f in (f'{r}_metrics.json', f'{r}.json', f'{r}_report.txt') if not os.path.exists(os.path.join(R, f))]
        item(not miss, f'boundary run {r}: the same three files' + (f' (missing {miss})' if miss else ''))
    if os.path.exists(os.path.join(R, 'boundary.txt')):
        b = open(os.path.join(R, 'boundary.txt')).read()
        m = re.search(r'first failing value ([\d.]+): failed in (\d+) of (\d+) runs', b)
        item(bool(m) and int(m.group(3)) >= 2, 'first failing value run twice' + (f' ({m.group(0)})' if m else ''))
    else:
        item(False, 'boundary.txt (values tried, results, last working / first failing)')

    # --- Failure analysis data -----------------------------------------------------
    moments = glob.glob(os.path.join(R, 'moment_*.txt'))
    ok = bool(moments) and all('detector:' in open(p).read() and 'fusion:' in open(p).read() for p in moments)
    item(ok, f'what each node published at the failure (detector, fusion, tracks, pose, behavior, command): '
             f'{", ".join(os.path.basename(p) for p in moments) or "none yet"}')

    # --- Repository ----------------------------------------------------------------
    def git(*args):
        return subprocess.run(['git', '-C', a.repo, *args], capture_output=True, text=True).stdout.strip()
    branch = git('branch', '--show-current')
    item(branch == 'final', f'on branch final (now: {branch or "?"})')
    tracked = git('ls-files')
    bags = [f for f in tracked.splitlines() if f.endswith(('.mcap', '.db3', '.bag'))]
    item(not bags, 'no bags committed' + (f': {bags}' if bags else ''))
    big = [f for f in os.listdir(R) if os.path.isfile(os.path.join(R, f))
           and os.path.getsize(os.path.join(R, f)) > 50e6]
    item(not big, 'no file over 50 MB in results/final' + (f': {big}' if big else ''))
    readme = open(os.path.join(a.repo, 'README.md')).read() if os.path.exists(os.path.join(a.repo, 'README.md')) else ''
    item(True if re.search(r'final report', readme, re.I) and re.search(r'AI', readme) else None,
         'README.md: AI disclosure for the final report, per member')
    tags = git('tag', '-l', 'final-report')
    item(True if tags else None, 'tag final-report pushed (git tag final-report && git push --tags)')
    item(None, 'final_report.pdf: 8-10 pages, six sections in order, YOUR text, reference use stated on page one')
    item(None, 'final_report.pdf and the repo link on Canvas; peer evaluation emailed within 48 h (your own words)')
    item(None, 'keep the bags in final_data until grades are posted')
    text = '\n'.join(out) + '\n'
    open(os.path.join(R, 'check.txt'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
