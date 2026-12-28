"""Optional compiled backend for the short p=1 MMTPL iterations in large.py."""
import ctypes as ct
import numpy as np


def optimize(path, x, ys, edges, p, a, shared, local, *, local_only=False):
    """Use a private copy for every proposal, retaining the last accepted model."""
    t, n, d = local.shape
    arr = np.ascontiguousarray
    i, j, w = edges
    i, j = arr(i, np.int64), arr(j, np.int64)
    w, y, x = arr(w, float), arr(ys, float), arr(x, float)
    if (x.shape != (n, d) or y.shape != (t, n) or a.shape != (t, d)
            or shared.shape != (t, d) or i.ndim != 1 or i.shape != j.shape
            or i.shape != w.shape or any(v.size and (v.min()<0 or v.max()>=n) for v in (i,j))
            or p.smooth <= 0 or p.inner < 1):
        raise ValueError('Invalid arrays for native MMTPL update')
    if not all(np.isfinite(v).all() for v in (x,y,w,a,shared,local)):
        raise ValueError('Non-finite solver input')
    lib = ct.CDLL(str(path))
    integer = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
    double = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    signature = [ct.c_int64]*4 + [double, double, integer, integer] + [double]*4 + [ct.c_double]*3
    if local_only and not hasattr(lib,'large_step_local'):
        raise RuntimeError('Rebuild large_step.cpp for the local-only ablation')
    step_fn = lib.large_step_local if local_only else lib.large_step
    step_fn.argtypes = signature + [ct.c_double, ct.c_int64]
    step_fn.restype = ct.c_int
    lib.large_objective.argtypes = signature
    lib.large_objective.restype = ct.c_double
    prefix = (t,n,d,len(w),x,y,i,j,w)
    penalty = (p.factor,p.fusion,p.l1)
    current = tuple(arr(v, float) for v in (a,shared,local))
    hist = [lib.large_objective(*prefix,*current,*penalty)]
    for step in range(p.outer):
        trial = tuple(v.copy() for v in current)
        if step_fn(*prefix,*trial,*penalty,p.smooth/(step+1),p.inner):
            raise MemoryError('Allocation failed in MMTPL update')
        cost = lib.large_objective(*prefix,*trial,*penalty)
        if not np.isfinite(cost):
            raise FloatingPointError('Non-finite MMTPL objective')
        if cost > hist[-1]:
            break
        hist.append(cost)
        current = trial
        if hist[-2]-cost <= 1e-3*hist[-2]:
            break
    return *current,hist
