"""Check fused coefficient passes against streamed edges and compare CPU time."""
from argparse import ArgumentParser
import os
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from repeated import load, partition
from fast_models import Graph, Params, fit, start
from tune import save


def paired(g, p, pair, library, repeats=1, part='full', warm=0):
    """Alternate the run order. Exclude one warm-up pair from timing."""
    if not g.stream:
        raise RuntimeError('Set MTPL_EDGE_LIB before constructing the graph')
    fits, times = {}, [[], []]
    for rep in range(repeats+1):
        for j in ((0, 1) if rep % 2 else (1, 0)):
            with patch.dict(os.environ, MTPL_PROX_LIB=library if j else ''):
                tic = process_time()
                fits[j] = fit(g, p, part, initial_pair=pair, warm_steps=warm)
                if rep:
                    times[j].append(process_time()-tic)
        for ref, actual in zip(fits[0], fits[1], strict=True):
            np.testing.assert_allclose(ref, actual, rtol=1e-9, atol=1e-10)
    baseline, native = np.median(times, axis=1)
    return dict(reference_s=baseline, native_s=native, speedup=baseline/native,
                steps=len(fits[0][1])-1, train=g.n, edges=len(g.i),
                max_dtheta=np.max(abs(fits[0][0]-fits[1][0])),
                max_dobjective=np.max(abs(fits[0][1]-fits[1][1])))


def test(library):
    rng = np.random.default_rng(7)
    x = [np.column_stack((rng.normal(size=(n, 5)), np.ones(n))) for n in (12, 16, 18)]
    x[0][:6] = x[0][0]
    y = [rng.normal(size=len(z)) for z in x]
    for method, power in [('MTPL', 1.), ('MMTPL', 1.), ('MMTPL', .5)]:
        g = Graph(x, y, method)
        if power != 1.:
            g = g.with_power(power)
        p = Params(1., .25, .4, .25, .0005, .01, rank=3, outer=4, inner=3)
        pair = start(g, p)
        original = [a.copy() for a in pair]
        for mode in ('full', 'local', 'global'):
            paired(g, p, pair, library, part=mode, warm=2)
        for a, b in zip(pair, original, strict=True):
            np.testing.assert_array_equal(a, b)
    print('Fused and streamed fits agree on unequal task sizes, ties and frozen blocks.')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--cache', default='.cache')
    p.add_argument('--seed', type=int, default=100270)
    p.add_argument('--out', type=Path)
    p.add_argument('--repeats', type=int, default=7)
    a = p.parse_args()
    lib = os.environ.get('MTPL_PROX_LIB')
    if a.repeats < 1 or not lib or not os.environ.get('MTPL_EDGE_LIB'):
        p.error('Set MTPL_EDGE_LIB and MTPL_PROX_LIB and use positive repeats')
    test(lib)
    if not a.out:
        return
    if a.out.exists():
        p.error('Choose a new output path')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for method, name, exponent in [('MMTPL', 'Computer', 1.), ('MMTPL', 'Parkinsons', 1.),
                                   ('MMTPL', 'WQ', 1.), ('MMTPL', 'WQ', .5),
                                   ('MTPL', 'School', 1.), ('MTPL', 'Sales', 1.)]:
        x, y = partition(*load(name, a.cache), name, method, a.seed)
        g = Graph(x[0], [z-z.mean() for z in y[0]], method)
        if exponent != 1.:
            g = g.with_power(exponent)
        cfg = Params(16, 0., .2, .25, .125, .015625, rank=5, outer=3, inner=2)
        result = paired(g, cfg, start(g, cfg), lib, repeats=a.repeats)
        print(method, name, exponent, result['speedup'], flush=True)
        rows.append(dict(method=method, dataset=name, p=exponent, seed=a.seed,
                         repeats=a.repeats, **result))
    save(a.out, rows)


if __name__ == '__main__':
    main()
