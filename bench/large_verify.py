"""Check the optional MMTPL accelerator against the original Python solver.

Run with MTPL_LARGE_LIB pointing to the compiled large_step.cpp library.
The benchmark uses only training and validation observations. It reports
process CPU time for fitting, excluding data preparation and predictions.
"""
from large import train, neighbors, evaluate, robust_inputs, overlap_diagnostic, plans, load, partition
import argparse
import csv
import os
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial import cKDTree
from large_neighbors import ProjectedIndex


def graph_check(name, root):
    """Time the two exact graph paths on one uncapped training split."""
    raw = load('SARCOS_full' if name == 'SARCOS' else name, root)
    xs, _ = partition(*raw, name, 'MMTPL', 30270)
    if name == 'RF1':
        xs = robust_inputs(xs)
    x, q = xs[0][0], xs[1][0]
    # Prime both libraries before the full-size check. No response is used.
    for tree in (None,cKDTree(x[:200])):
        neighbors(x[:200],x[:200],True,tree)
    timings = []
    for accelerated in (False,True):
        start = process_time()
        index = ProjectedIndex if name=='SARCOS' else cKDTree
        tree = index(x) if accelerated else None
        edges = neighbors(x,x,True,tree)
        queries = neighbors(x,q,False,tree)
        timings.append(process_time()-start)
        if not accelerated:
            reference = edges
            ref_query = queries
    for a,b in zip(reference,edges):
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    # Equal-distance neighbors may appear in a different order.
    def canonical(query):
        _,i,j,w = query
        order = np.lexsort((j,i))
        return i[order],j[order],w[order]
    for a,b in zip(canonical(queries),canonical(ref_query)):
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    yield dict(dataset=name, seed=30270, projected=int(name=='SARCOS'),
               train_rows=len(x), validation_rows=len(q),
               training_edges=len(edges[0]), validation_edges=len(queries[1]),
               max_graph_weight_delta=np.max(abs(reference[2]-edges[2])),
               brute_cpu_s=timings[0],tree_cpu_s=timings[1],
               setup_speedup=timings[0]/timings[1])


def verify(name, root, size, repeats, native):
    raw = load('SARCOS_full' if name == 'SARCOS' else name, root)
    xs, ys = partition(*raw, name, 'MMTPL', 30270, limit=size)
    if name == 'RF1':
        xs = robust_inputs(xs)
    x = xs[0][0]
    v = xs[1][0]
    means = [y.mean() for y in ys[0]]
    y0 = [a - b for a, b in zip(ys[0], means)]
    tree = cKDTree(x)
    edges = [neighbors(x,x,True), neighbors(x,x,True,tree)]
    val = [neighbors(x,v,False), neighbors(x,v,False,tree)]
    for u, z in zip(*edges):
        np.testing.assert_allclose(u, z, rtol=0, atol=1e-12)
    for p in plans(name):
        seconds = np.zeros((2,repeats))
        result = [None, None]
        for trial in range(repeats + 1):
            for idx in ((0,1) if trial % 2 else (1,0)):
                if idx:
                    os.environ['MTPL_LARGE_LIB'] = native
                else:
                    os.environ.pop('MTPL_LARGE_LIB', None)
                start = process_time()
                result[idx] = train(x, y0, edges[idx], p)
                if trial:
                    seconds[idx,trial-1] = process_time() - start
        for u, z in zip(*result):
            np.testing.assert_allclose(u, z, rtol=1e-9, atol=1e-8)
        pred = [evaluate(model,q,means) for model,q in zip(result,val)]
        np.testing.assert_allclose(*pred, atol=1e-7, rtol=1e-8)
        ref, opt = np.median(seconds,axis=1)
        yield dict(dataset=name, robust_inputs=int(name == 'RF1'), ridge=p.ridge,
                   train_rows=len(x), targets=len(y0), training_edges=len(edges[0][0]),
                   outer_steps=len(result[0][-1])-1, repeats=repeats,
                   max_validation_delta=np.max(np.abs(pred[0]-pred[1])),
                   python_fit_cpu_s=ref, native_fit_cpu_s=opt, fit_speedup=ref/opt)


def self_test():
    # The tied-neighbor expansion must also preserve repeated design rows.
    x = np.repeat(np.eye(2),8,axis=0)
    for is_train in (True, False):
        old = neighbors(x,x,is_train)
        for index in (cKDTree(x),ProjectedIndex(x)):
            new = neighbors(x,x,is_train,index)
            for a,b in zip(old,new):
                np.testing.assert_array_equal(a,b)
    # Changing the held-out features cannot change training preprocessing.
    train_x = np.column_stack([np.arange(20.),np.ones(20)])
    out_a = robust_inputs([[train_x], [train_x]])
    out_b = robust_inputs([[train_x], [train_x*1e6]])
    np.testing.assert_array_equal(out_a[0][0],out_b[0][0])
    np.testing.assert_allclose(out_a[0][0][:,-1],1)
    # Exclude train and validation matches. Keep both copies of an
    # otherwise unseen row, with predictions in task-major order.
    x = np.array([[0.],[1.],[2.]])
    y = [np.array([2.,3.,4.,5.]), np.array([1.,4.,7.,9.])]
    pred = np.array([0.,0.,5.,6.,0.,0.,9.,11.])
    counts = overlap_diagnostic([x[:1],x[1:2],x[[0,1,2,2]]],y,pred)
    assert counts['seen_train_rows']==1 and counts['seen_dev_rows']==2
    assert counts['unseen_rows']==2 and counts['unseen_rmse']==1.5


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--size', type=int, default=1200)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--graph-only',action='store_true',
                    help='Compare exact nearest neighbors on the full training and validation designs')
    ap.add_argument('--out', type=Path, default=Path('results/large_verify.csv'))
    args = ap.parse_args()
    native = os.environ.get('MTPL_LARGE_LIB')
    if (not args.graph_only and not native) or args.repeats < 1 or args.size < 20:
        ap.error('Set MTPL_LARGE_LIB and use at least one repeat and 20 observations')
    self_test()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    writer = None
    try:
        with args.out.open('w',newline='') as f:
            for name in ('RF1','SARCOS'):
                rows = graph_check(name,args.cache) if args.graph_only else verify(
                    name,args.cache,args.size,args.repeats,native)
                for row in rows:
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print(row,flush=True)
    finally:
        if native:
            os.environ['MTPL_LARGE_LIB'] = native


if __name__ == '__main__':
    main()
