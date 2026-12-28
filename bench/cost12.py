"""Measure the added work and the savings of joint-only selection in one process."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import process_time_ns

from audit_tuning import check, read
from repeated import load
from tune import save
from tune12 import CASES, rating, run, voice

SEEDS = range(1330270, 1330273)
MODES = ('v11', 'v12', 'controls')


def measure(raw, case, seed, offset):
    """Run each workflow once, rotating first position across measurements."""
    results, elapsed = {}, {}
    order = MODES[offset:]+MODES[:offset]
    for mode in order:
        t = process_time_ns()
        if mode == 'controls':
            if case in rating.METHODS:
                result = rating.run(raw, case, seed)
            else:
                result = voice.run(voice.voice_prior.transform(raw), seed, case)
        else:
            result = run(raw, case, seed, ('grid',), reference=mode == 'v11')
        elapsed[mode] = process_time_ns()-t
        results[mode] = result
    scores, trials = results['controls']
    for mode, arm in [('v11', 'v11'), ('v12', 'full')]:
        chosen, hist = results[mode]
        target = [r for r in scores if r['arm'] == arm and
                  r.get('policy', 'independent') == 'independent']
        expected = [r for r in trials if r['arm'] == arm]
        check(len(chosen) == len(target) == 1 and len(hist) == len(expected) == 14, 'Grid size')
        for a, b in zip(hist, expected, strict=True):
            check(a['trial'] == b['trial'] and a['validation'] == b['validation'], 'Trial mismatch')
        check(all(chosen[0][k] == target[0][k] for k in
                  ('trial', 'validation', 'rmse', 'nmse', 'mae', 'undefined')), 'Fit mismatch')
    return dict(case=case, seed=seed, first=order[0], equal=1, **elapsed)


def summarize(records):
    summary = []
    for case in CASES:
        part = [r for r in records if r['case'] == case]
        check(len(part) == len(SEEDS), 'Missing cases')
        for i, (row, seed) in enumerate(zip(part, SEEDS, strict=True)):
            check(int(row['seed']) == seed and row['first'] == MODES[i] and
                  int(row['equal']) == 1 and all(int(row[k]) > 0 for k in MODES), 'Bad trial')
        a, b, c = [median(int(r[k]) for r in part)/1e9 for k in MODES]
        summary.append(dict(case=case, n=len(part), v11_s=a, v12_s=b, controls_s=c,
                            cost_ratio=b/a, skip_speedup=c/b))
    check(len(records) == len(CASES)*len(SEEDS), 'Unexpected timing rows')
    return summary


def main(folder, cache, audit):
    paths = folder/'cost.csv', folder/'cost_summary.csv'
    if audit:
        expected = summarize(read(paths[0]))
        check(read(paths[1]) == [{k: str(v) for k, v in r.items()} for r in expected],
              'Timing summary mismatch')
        print('Checked v11 and v12 grid-only CPU timings and control parity.')
        return
    folder.mkdir(parents=True, exist_ok=True)
    check(not any(p.exists() for p in paths), 'Choose fresh output paths')
    out = []
    for case in CASES:
        data = load('Computer' if case in rating.METHODS else voice.NAME, cache)
        measure(data, case, SEEDS.start-1, 0)
        for i, seed in enumerate(SEEDS):
            out.append(measure(data, case, seed, i))
            print(out[-1], flush=True)
    save(paths[0], out)
    save(paths[1], summarize(out))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    main(args.folder, args.cache, args.audit)
