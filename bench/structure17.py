"""Training-only region proposals and joint selection. See structure17.md."""
from argparse import ArgumentParser
from copy import copy
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor

import structure16 as prior
from audit_tuning import check, read
from fast_models import Params, native_predict, objective, parameters, queries
from structure16 import METRICS, NOISE, POWERS, SIZES, STRENGTHS, recovery, rmse, samples
from tune import save

SEEDS = range(1740270, 1740290)
STAGES = ('v16', 'regions', 'shrink')
POLICIES = ('v16', 'error', 'compact')


def refit(x, y, labels):
    """Fit sparse task slopes after profiling out the region-specific intercepts."""
    n, d = x.shape
    h = np.eye(labels.max()+1)[labels]
    mx = h.T@x[:, :-1]/h.sum(axis=0)[:, None]
    my = h.T@y/h.sum(axis=0)[:, None]
    t, r = x[:, :-1]-mx[labels], y-my[labels]
    gram = t.T@t+1e-6*np.eye(d-1)
    rhs = t.T@r
    inv = np.linalg.inv(gram)
    importance = np.linalg.norm(inv@rhs, axis=1)/np.sqrt(np.diag(inv))
    order = np.argsort(-importance, kind='stable')
    best = np.inf
    for count in range(d):
        keep = order[:count]
        candidate = np.zeros_like(rhs)
        candidate[keep] = np.linalg.solve(gram[np.ix_(keep, keep)], rhs[keep])
        rss = np.sum((r-t@candidate)**2)
        # BIC-style training score. Charge for both an intercept and a split.
        score = n*np.log(max(rss/n, 1e-12))+(count+2*h.shape[1])*np.log(n)
        if score < best:
            best, slopes = score, candidate
    return best, slopes, (my-mx@slopes)[labels]


def propose(g, warm):
    """Explore training partitions shared across tasks. No validation or true regions."""
    x, y = g.xs[0], np.asarray(g.ys).T
    n = len(x)
    check(g.method == 'MMTPL' and g.equal and np.all(x[:, -1] == 1.) and
          all(np.array_equal(mat, x) for mat in g.xs), 'Expected common training designs')
    prior_slopes = warm[g.start, :-1]
    check(np.array_equal(warm[:, :-1], prior_slopes[g.task]), 'Need task-wide warm slopes')
    residual = y-x[:, :-1]@prior_slopes.T
    best = refit(x, y, np.zeros(n, int))
    selected_tree = None
    for k in range(2, int(np.sqrt(n))+1):
        tree = DecisionTreeRegressor(max_leaf_nodes=k, min_samples_leaf=max(2, int(np.log(n))),
                                     random_state=0)
        leaves = tree.fit(x[:, :-1], residual).apply(x[:, :-1])
        if len(np.unique(leaves)) < k:
            break
        trial = refit(x, y, np.unique(leaves, return_inverse=True)[1])
        if trial[0] < best[0]:
            best, selected_tree = trial, tree
    _, slopes, offsets = best
    # Common loadings on active slopes. The local corrections are bias only.
    a = np.column_stack((slopes.T, np.maximum(offsets.std(axis=0), .01)))
    b = np.zeros((g.T+g.n, g.d))
    b[:g.T, :-1] = np.any(slopes != 0., axis=1)
    b[g.T:, -1] = (offsets/a[:, -1]).T.ravel()
    return (a, b), selected_tree


def adjust(g, proposal, cfg):
    """Exactly balance the candidate columns, then shrink the local offsets."""
    a, b = proposal
    # All nonzero edge differences are in the final coordinate.
    u = cfg.factor*np.linalg.norm(a, axis=0)
    v = cfg.l1*np.abs(b).sum(axis=0)
    v[-1] += cfg.fusion*g.fusion_norm(g.dist(b))
    scale = np.sqrt(np.divide(v, u, out=np.ones(g.d), where=(u > 0) & (v > 0)))
    a, b = a*scale, b/scale
    full = objective(g, a, b, cfg)[0]
    z = a[g.task, -1]*b[g.T:, -1]
    residual = g.y-np.einsum('ij,ij->i', g.x[:, :-1], (a*b[:g.T])[g.task, :-1])
    energy = z@z
    alpha = np.clip((z@residual-.5*v[-1]/scale[-1])/energy, 0., 1.) if energy else 0.
    shrunk = b.copy()
    shrunk[g.T:, -1] *= alpha
    loss = objective(g, a, shrunk, cfg)[0]
    return (a, b), (a, shrunk), full, loss, alpha


def validation(theta, g, q, truth):
    """Delta-method standard error across rows, retaining within-row dependence."""
    squared = (native_predict(theta, q).reshape(g.T, -1)-truth.T)**2
    mean = squared.mean(axis=1, keepdims=True)
    roots = np.sqrt(mean)
    influence = np.divide(squared-mean, 2*roots, out=np.zeros_like(squared), where=roots > 0)
    se = influence.mean(axis=0).std(ddof=1)/np.sqrt(len(truth))
    rows = theta.reshape(g.T, -1, g.d)
    groups = sum(len(np.unique(t, axis=0)) for t in rows)
    active = np.any(theta[:, :-1] != 0., axis=0).sum()
    return dict(validation=roots.mean(), se=se, count=groups, active=active)


def train(x, y, vx, vy, *, details=False):
    """Reuse the full v16 grid and add two objective-guarded checkpoints."""
    g, trace, models, (_, warm) = prior.train(x, y, vx, vy)
    q = queries(g, [vx]*g.T)
    pair, tree = propose(g, warm)
    rows, candidates = [], {}
    for graph, frac in product((g, g.with_power(.5)), STRENGTHS):
        p = graph.p
        trial = trace[p, frac]
        cfg = Params(.5, 0., 1., 2., trial['fusion'], .015)
        reference = trial['final']
        raw, small, full, loss, alpha = adjust(graph, pair, cfg)
        for stage, value, ratio in zip(STAGES, (reference, full, loss), (1., 1., alpha)):
            accepted = stage == 'v16' or value < reference
            if stage == 'v16':
                theta = models['polished', p, frac]
            else:
                theta = parameters(g, *(raw if stage == 'regions' else small))
            key = p, frac, stage
            if accepted:
                candidates[key] = theta
            scores = validation(theta, g, q, vy) if accepted else dict(
                validation='', se='', count='', active='')
            if stage == 'v16':
                check(scores['validation'] == trial['polished'], 'Changed reference validation')
            rows.append(dict(p=p, strength=frac, stage=stage, fusion=cfg.fusion,
                             energy=trial['energy'], norm=trial['norm'],
                             reference=reference, loss=value, alpha=ratio,
                             accepted=int(accepted), **scores))
    if details:
        return g, rows, candidates, parameters(g, *pair), tree
    return g, rows, candidates


def choices(rows):
    """Select both fixed powers and the exponent itself without test scores."""
    for p in (*POWERS, 0.):
        accepted = [r for r in rows if int(r['accepted']) and (not p or float(r['p']) == p)]
        def score(r):
            return float(r['validation'])
        old = min((r for r in accepted if r['stage'] == 'v16'), key=score)
        best = min(accepted, key=score)
        near = [r for r in accepted if score(r) <= score(best)+float(best['se'])]
        compact = min(near, key=lambda r: (int(r['count'])+3*int(r['active']), score(r)))
        for policy, chosen in zip(POLICIES, (old, best, compact)):
            yield p, policy, (float(chosen['p']), float(chosen['strength']), chosen['stage'])


def run(n, noise, seed, data=None):
    x, y, region, truth = samples(seed, noise) if data is None else data
    g, rows, models = train(x[:n], y[:n], x[200:400], y[200:400])
    frozen = list(choices(rows))
    q = queries(g, [x[400:]]*g.T)
    meta = dict(n=n, noise=noise, seed=seed)
    tests, cache = [], {}
    for fixed, policy, key in frozen:
        if key not in cache:
            theta = models[key]
            cache[key] = dict(**recovery(theta, region[:n], truth[:, :n]),
                              rmse=rmse(theta, q, y[400:]))
        p, frac, stage = key
        tests.append(dict(**meta, fixed=fixed, policy=policy, p=p, strength=frac, stage=stage,
                          **cache[key]))
    return [dict(**meta, **r) for r in rows], tests


def experiment(folder):
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/f'{k}.csv' for k in ('trials', 'tests')]
    check(not any(f.exists() for f in files), 'Use a fresh folder')
    blocks = ([], [])
    for key in product(SIZES, NOISE, SEEDS):
        for block, records in zip(blocks, run(*key)):
            block.extend(records)
        if key[-1] == SEEDS[-1]:
            print(*key[:2], flush=True)
    for file, rows in zip(files, blocks):
        save(file, rows)


def verify(rows, tests):
    """Check the loss guard, budgets, selection and shared test scores."""
    n = int(rows[0]['n'])
    logged, common = {}, {}
    for r, expected in zip(rows, product(POWERS, STRENGTHS, STAGES), strict=True):
        key = p, f, stage = float(r['p']), float(r['strength']), r['stage']
        energy, norm, ref, value, alpha = (float(r[k]) for k in
                                           ('energy', 'norm', 'reference', 'loss', 'alpha'))
        check(key == expected and 0 < norm < np.inf and 0 < energy < np.inf and
              energy == common.setdefault('energy', energy) and
              norm == common.setdefault(p, norm) and float(r['fusion']) == f*energy/norm,
              'Invalid order or strength normalization')
        check(0 < ref < np.inf and 0 <= value < np.inf and
              ref == common.setdefault((p, f), ref) and (stage != 'v16' or ref == value) and
              (alpha == 1. if stage != 'shrink' else 0 <= alpha <= 1.) and
              int(r['accepted']) == int(stage == 'v16' or value < ref), 'Invalid loss guard')
        if stage == 'shrink':
            check(value <= float(logged[p, f, 'regions']['loss'])*(1.+1e-12)+1e-12,
                  'Shrinkage increased the proposal objective')
        if int(r['accepted']):
            check(0 <= float(r['validation']) < np.inf and 0 <= float(r['se']) < np.inf and
                  3 <= int(r['count']) <= 3*n and 0 <= int(r['active']) <= 12,
                  'Invalid validation or complexity')
        else:
            check(all(r[k] == '' for k in ('validation', 'se', 'count', 'active')),
                  'Rejected checkpoint scored')
        logged[key] = r

    selected, repeated = {}, {}
    for r, (fixed, policy, key) in zip(tests, choices(rows), strict=True):
        check(float(r['fixed']) == fixed and r['policy'] == policy and
              (float(r['p']), float(r['strength']), r['stage']) == key, 'Changed selection')
        values = tuple(float(r[k]) for k in METRICS)
        ari, f1, groups, active, error, risk = values
        check(-1 <= ari <= 1 and groups == int(logged[key]['count'])/3 and
              active == int(logged[key]['active']) and
              f1 in [2*tp/(3+active) for tp in range(max(0, int(active)-9),
                                                     min(3, int(active))+1)] and
              0 <= error < np.inf and 0 <= risk < np.inf and
              values == repeated.setdefault(key, values), 'Invalid recovery or test score')
        selected[fixed, policy] = r
    return selected


def summarize(n, noise, runs):
    for fixed, policy in product((*POWERS, 0.), POLICIES):
        rows = [block[fixed, policy] for block in runs]
        old = [block[fixed, 'v16'] for block in runs]
        for metric in METRICS:
            v, baseline = [np.array([float(r[metric]) for r in group]) for group in (rows, old)]
            diff = v-baseline
            yield dict(n=n, noise=noise, fixed=fixed, policy=policy, metric=metric,
                       seeds=len(runs), mean=v.mean(), sd=v.std(ddof=1), delta=diff.mean(),
                       paired_sd=diff.std(ddof=1), higher=sum(diff > 0), lower=sum(diff < 0),
                       ties=sum(diff == 0), half=sum(float(r['p']) == .5 for r in rows),
                       projected=sum(r['stage'] == 'regions' for r in rows),
                       shrunk=sum(r['stage'] == 'shrink' for r in rows))


def strings(rows):
    return [{k: str(v) for k, v in r.items()} for r in rows]


# Independent follow-up, using paired axis-aligned and oblique boundaries.
EXTRA = range(1750270, 1750290)
SHAPES = ('axis', 'oblique')
ARMS = ('v16', 'compact', 'proposal')
DIAGNOSTICS = ('ari', 'f1', 'rmse', 'weighted', 'direct')


def oblique(x, truth):
    """Generator-only orthogonal transformation on all zero-slope features."""
    cols = np.flatnonzero(~np.any(truth[:, :, :-1] != 0., axis=(0, 1)))
    check(cols[0] == 0 and len(cols) > 1, 'Expected a zero-slope grouping coordinate')
    v = np.full(len(cols), -1/np.sqrt(len(cols)))
    v[0] += 1.
    reflection = np.eye(len(cols))-2*np.outer(v, v)/(v@v)
    rotated = x.copy()
    rotated[:, cols] = x[:, cols]@reflection
    return rotated


def follow(n, noise, seed, shape):
    x, y, region, truth = samples(seed, noise)
    if shape == 'oblique':
        x = oblique(x, truth)
    g, rows, models, proposal, tree = train(x[:n], y[:n], x[200:400], y[200:400], details=True)
    chosen = {policy: key for fixed, policy, key in choices(rows) if not fixed}
    test, target = x[400:], y[400:]
    plain = queries(g, [test]*g.T)
    weights = np.ones(g.d)
    owners = np.zeros(len(test), int)
    if tree is not None:
        weights[:-1] += (g.d-2)*tree.feature_importances_
        ids, first = np.unique(tree.apply(x[:n, :-1]), return_index=True)
        owners = first[np.searchsorted(ids, tree.apply(test[:, :-1]))]
    # Transform only neighbor lookup. Evaluate the original linear coefficients
    # on the original test coordinates.
    lookup = copy(g)
    lookup.xs = [x[:n]*weights]*g.T
    weighted = (plain[0], *queries(lookup, [test*weights]*g.T)[1:])
    leaf = proposal.reshape(g.T, n, g.d)[:, owners]
    residual = np.einsum('tnd,nd->nt', leaf, test)-target
    direct = np.sqrt(np.mean(residual**2, axis=0)).mean()
    for arm in ARMS:
        key = chosen.get(arm)
        theta = models[key] if key else proposal
        info = recovery(theta, region[:n], truth[:, :n])
        p, strength, stage = key or ('', '', 'proposal')
        yield dict(n=n, noise=noise, seed=seed, shape=shape, arm=arm,
                   p=p, strength=strength, stage=stage, ari=info['ari'], f1=info['f1'],
                   rmse=rmse(theta, plain, target), weighted=rmse(theta, weighted, target),
                   direct=direct if arm == 'proposal' else '')


def followup(folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'diagnostic.csv'
    check(not path.exists(), 'Output exists')
    records = []
    for key in product(SIZES, NOISE, EXTRA, SHAPES):
        records.extend(follow(*key))
        if key[2] == EXTRA[-1] and key[3] == SHAPES[-1]:
            print(*key[:2], 'diagnostic', flush=True)
    save(path, records)


def check_summary(folder, name, rows, create):
    path = folder/name
    if create:
        check(not path.exists(), 'Output exists')
        save(path, rows)
    check(read(path) == strings(rows), 'Incorrect paired summaries')


def diagnostic_audit(folder, create, replay):
    saved = read(folder/'diagnostic.csv')
    groups, results = {}, []
    expected = product(SIZES, NOISE, EXTRA, SHAPES, ARMS)
    for r, key in zip(saved, expected, strict=True):
        n, noise, seed, shape, arm = key
        check(key == (int(r['n']), float(r['noise']), int(r['seed']), r['shape'], r['arm']),
              'Wrong follow-up row')
        check(-1 <= float(r['ari']) <= 1 and 0 <= float(r['f1']) <= 1 and
              all(0 <= float(r[k]) < np.inf for k in ('rmse', 'weighted')), 'Invalid diagnostic')
        if arm == 'proposal':
            check(r['p'] == r['strength'] == '' and r['stage'] == arm and
                  0 <= float(r['direct']) < np.inf, 'Invalid direct control')
        else:
            check(r['direct'] == '' and float(r['p']) in POWERS and
                  float(r['strength']) in STRENGTHS and r['stage'] in STAGES and
                  (arm != 'v16' or r['stage'] == 'v16'), 'Invalid diagnostic fit')
        groups.setdefault((n, noise, shape, arm), []).append(r)
    for n, noise, shape in product(SIZES, NOISE, SHAPES):
        if replay:
            live = strings(follow(n, noise, EXTRA[0], shape))
            check(live == [groups[n, noise, shape, a][0] for a in ARMS], 'Diagnostic replay')
        for arm in ARMS:
            block = groups[n, noise, shape, arm]
            keys = DIAGNOSTICS if arm == 'proposal' else DIAGNOSTICS[:-1]
            results.append(dict(n=n, noise=noise, shape=shape, arm=arm, seeds=len(block),
                                **{k: np.mean([float(r[k]) for r in block]) for k in keys},
                                **({} if arm == 'proposal' else {'direct': ''})))
    check_summary(folder, 'diagnostic_summary.csv', results, create)


def audit(folder, replay=False, create=False):
    def load(name):
        blocks = {}
        for r in read(folder/(name+'.csv')):
            split = int(r['n']), float(r['noise']), int(r['seed'])
            blocks.setdefault(split, []).append(r)
        check(blocks.keys() == set(product(SIZES, NOISE, SEEDS)), 'Split coverage')
        return blocks

    logs, tests = load('trials'), load('tests')
    results = []
    for n, noise in product(SIZES, NOISE):
        runs = []
        for seed in SEEDS:
            key = n, noise, seed
            runs.append(verify(logs[key], tests[key]))
            if replay and seed == SEEDS[0]:
                raw, scores = run(*key)
                check(strings(raw) == logs[key] and strings(scores) == tests[key], 'Replay mismatch')
        results.extend(summarize(n, noise, runs))
    check_summary(folder, 'summary.csv', results, create)
    diagnostic_audit(folder, create, replay)
    print('Region proposal replay passed.' if replay else 'Region proposal audit passed.')


def small():
    n, noise, seed = 32, .15, 1700000
    x, y, region, truth = samples(seed, noise)
    rotated = oblique(x, truth)
    np.testing.assert_allclose(rotated[:n]@rotated[:n].T, x[:n]@x[:n].T, atol=1e-10)
    np.testing.assert_array_equal((truth*rotated).sum(axis=2), (truth*x).sum(axis=2))
    raw, scores = run(n, noise, seed, (x, y, region, truth))
    selected = verify(raw, scores)
    previous = prior.run(n, noise, seed)[1]
    for r in previous:
        if r['stage'] == 'polished' and r['policy'] == 'independent':
            check(all(r[k] == selected[r['p'], 'v16'][k] for k in ('strength', *METRICS)),
                  'Different v16 control')
    y[400:] += 100.
    new, changed = run(n, noise, seed, (x, y, np.roll(region, 3), -truth))
    check(new == raw and all(a['rmse'] > b['rmse']+90 and
                             all(a[k] == b[k] for k in ('p', 'stage', 'strength'))
                             for a, b in zip(changed, scores, strict=True)),
          'Evaluation data affected a fit or decision')
    for edit in (dict(accepted=0), dict(loss=np.nan), dict(validation=np.inf), dict(fusion=0.)):
        with np.testing.assert_raises(ValueError):
            verify([dict(raw[0], **edit), *raw[1:]], scores)
    for edit in (dict(strength=0.), dict(policy='error'), dict(f1=.01)):
        with np.testing.assert_raises(ValueError):
            verify(raw, [dict(scores[0], **edit), *scores[1:]])
    print('v16 parity, label isolation, descent and audit checks passed.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('run', 'check', 'audit', 'replay', 'summarize'):
        mode.add_argument('--'+name, action='store_true')
    parser.add_argument('--out', type=Path, default=Path('results/structure17'))
    args = parser.parse_args()
    if args.run:
        experiment(args.out)
        followup(args.out)
    elif args.check:
        small()
    else:
        audit(args.out, args.replay, args.summarize)
