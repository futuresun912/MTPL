"""Checked C-order interface for the optional factor and residual kernels."""
import ctypes as ct
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=4)
def _kernel(path):
    fn = ct.CDLL(path).factor_block
    idx = np.ctypeslib.ndpointer(np.int64, flags=('C_CONTIGUOUS', 'ALIGNED'))
    val = np.ctypeslib.ndpointer(np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
    fn.argtypes = [ct.c_int64]*6 + [idx] + [val]*5 + [ct.c_double]*2
    fn.restype = ct.c_int
    return fn


def block(path, g, a, f, p, *, rate=None):
    """Return residuals if rate is None, otherwise a fresh A after p.inner steps."""
    n, t, d = g.n, g.T, g.d
    multi = g.method == 'MMTPL'
    if (f.ndim != 2 or f.shape[0] != n+t or g.task.shape != (n,)
            or g.y.shape != (n,) or g.x.shape != (n, d)
            or g.method not in ('MTPL', 'MMTPL')):
        raise ValueError('Invalid factor inputs')
    k = f.shape[1]
    if (a.shape != ((t, d) if multi else (t, d, k)) or (multi and k != d)
            or min(n, t, d, k) < 1):
        raise ValueError('Invalid factor dimensions')
    if rate is None:
        steps, rate, shape = -1, 0., (n,)
    else:
        steps, shape = p.inner, a.shape
        if not isinstance(steps, (int, np.integer)) or not 0 <= steps < 2**63:
            raise ValueError('Invalid inner iteration count')
    out = np.empty(shape)
    task = np.ascontiguousarray(g.task, dtype=np.int64)
    arrays = (np.ascontiguousarray(v, dtype=float) for v in (g.x, g.y, a, f))
    status = _kernel(path)(n, t, d, k, steps, multi, task, *arrays, out, p.factor, rate)
    if status == 2:
        raise MemoryError('Factor kernel workspace allocation failed')
    if status:
        raise ValueError('Invalid task index or dimensions')
    return out
