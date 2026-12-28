"""Check streamed edge operations and time complete fits on training splits."""
import os
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np
from repeated import load, partition
from fast_models import Graph, Params, start, fit
from tune import save


def compare(x, y, method, power, library, repeats, seed):
    # Deliberately exclude graph setup, initialization and prediction.
    os.environ.pop('MTPL_EDGE_LIB', None)
    base = Graph(x, y, method)
    os.environ['MTPL_EDGE_LIB'] = str(library)
    streamed = Graph(x, y, method)
    if power == .5:
        base, streamed = base.with_power(power), streamed.with_power(power)
    p = Params(16, 0., .2, .25, .125, .015625, rank=5, outer=3, inner=2)
    pair = start(base, p)
    times = [[], []]
    out = {}
    for i in range(repeats+1):
        order = (0, 1) if i % 2 else (1, 0)
        for k in order:
            tic = process_time()
            out[k] = fit((base, streamed)[k], p, initial_pair=pair)
            if i:
                times[k].append(process_time()-tic)
        for a, b in zip(out[0], out[1]):
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)
    t0, t1 = np.median(times, axis=1)
    return dict(method=method, p=power, seed=seed, repeats=repeats,
                train=base.n, edges=len(base.i), steps=len(out[0][1])-1,
                reference_s=t0, streamed_s=t1, speedup=t0/t1,
                max_dtheta=np.abs(out[0][0]-out[1][0]).max(),
                max_dobj=np.abs(out[0][1]-out[1][1]).max())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--seed', type=int, default=100270)
    parser.add_argument('--out', type=Path, default=Path('results/edge_speed.csv'))
    parser.add_argument('--repeats', type=int, default=7)
    args = parser.parse_args()
    path = os.environ.get('MTPL_EDGE_LIB')
    if args.repeats < 1 or not path:
        parser.error('Set MTPL_EDGE_LIB and specify positive repeats')
    results = []
    for method, name, p in [('MMTPL', 'Computer', 1.), ('MMTPL', 'Parkinsons', 1.),
                            ('MMTPL', 'WQ', 1.), ('MMTPL', 'WQ', .5),
                            ('MTPL', 'School', 1.), ('MTPL', 'Sales', 1.)]:
        xs, ys = partition(*load(name, args.cache), name, method, args.seed)
        row = compare(xs[0], [v-v.mean() for v in ys[0]], method, p, path,
                      args.repeats, args.seed)
        print(method, name, p, row['speedup'], flush=True)
        results.append(dict(dataset=name, **row))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, results)


if __name__ == '__main__':
    main()
