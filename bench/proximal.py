"""Checked interface to the optional batched coefficient update."""
import ctypes as ct
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=4)
def _kernel(path):
    fn = ct.CDLL(path).prox_step
    idx = np.ctypeslib.ndpointer(np.int64, flags=('C_CONTIGUOUS', 'ALIGNED'))
    val = np.ctypeslib.ndpointer(np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
    fn.argtypes = [ct.c_int64]*7 + [idx]*3 + [val]*6 + [ct.c_double]*2
    fn.restype = ct.c_int
    return fn


def update(path, g, z, f, laplacian, degree, p, rate, freeze):
    n, t, d = g.n, g.T, f.shape[1]
    edges = laplacian.edges
    stop = freeze.stop if freeze.stop is not None else n+t
    if (f.shape != (n+t, d) or z.shape != (n, d) or g.y.shape != (n,)
            or g.task.shape != (n,) or degree.shape != (n+t,)
            or edges.i.ndim != 1 or edges.i.shape != edges.j.shape
            or edges.i.shape != laplacian.w.shape or edges.n != n+t
            or not isinstance(p.inner, (int, np.integer))):
        raise ValueError('Inconsistent proximal update arrays or step count')
    out = np.empty(f.shape)
    ids = (np.ascontiguousarray(v, np.int64) for v in (g.task, edges.i, edges.j))
    args = (np.ascontiguousarray(v, float) for v in (laplacian.w, degree, z, g.y, f))
    if _kernel(path)(n, t, d, len(edges.i), p.inner, freeze.start, stop,
                     *ids, *args, out, p.l1, rate):
        raise ValueError('Invalid indices or step count in coefficient update')
    return out
