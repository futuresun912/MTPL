"""Optional O(E) working space for graph distances and matrix products."""
import ctypes as ct
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=8)
def _nearest(path):
    fn = getattr(ct.CDLL(str(path)), 'mtpl_nearest5', None)
    if fn is None:
        return None
    integers = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
    doubles = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    fn.argtypes = [ct.c_int64]*5 + [doubles]*3 + [integers]*2 + [doubles]
    fn.restype = ct.c_int64
    return fn


def nearest5(path, x, query, self_query):
    """Return None on unsupported inputs, old libraries or large tie sets."""
    fn = _nearest(path)
    if (fn is None or not isinstance(x, np.ndarray) or not isinstance(query, np.ndarray)
            or x.ndim != 2 or query.ndim != 2 or x.shape[1] != query.shape[1]
            or x.dtype != np.float64 or query.dtype != np.float64
            or not np.isfinite(x).all() or not np.isfinite(query).all()):
        return None
    n, d = x.shape
    cap = 8*len(query)
    i, j = np.empty((2, cap), dtype=np.int64)
    values = np.empty(cap)
    count = fn(n, d, len(query), int(self_query), cap, np.ascontiguousarray(x.T),
               np.ascontiguousarray(query), np.empty(n), i, j, values)
    if count < 0:
        return None
    return i[:count], j[:count], np.sqrt(values[:count])


class Edges:
    def __init__(self, path, n, i, j):
        self.i = np.ascontiguousarray(i, dtype=np.int64)
        self.j = np.ascontiguousarray(j, dtype=np.int64)
        if (self.i.ndim != 1 or self.j.shape != self.i.shape or n <= 0 or
                any(v.size and (v.min()<0 or v.max()>=n) for v in (self.i,self.j))):
            raise ValueError('Invalid edge list')
        self.n = n
        self.lib = ct.CDLL(str(path))
        indices = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
        values = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        args = [ct.c_int64]*3 + [indices]*2
        self.lib.edge_distances.argtypes = args + [values]*2
        self.lib.edge_distances.restype = ct.c_int
        self.lib.edge_product.argtypes = args + [values]*3
        self.lib.edge_product.restype = ct.c_int

    def _args(self, v):
        if v.ndim != 2 or len(v) != self.n or self.i.shape != self.j.shape:
            raise ValueError('Inconsistent shape in graph operation')
        return self.n, v.shape[1], len(self.i), self.i, self.j

    def dist(self, v):
        out = np.empty(len(self.i))
        if self.lib.edge_distances(*self._args(v), np.ascontiguousarray(v, float), out):
            raise ValueError('Bad graph endpoints')
        return out

    def laplacian(self, u):
        w = np.ascontiguousarray(u, float)
        if w.shape != self.i.shape:
            raise ValueError('Expected one weight per edge')
        degree = np.bincount(self.i, w, minlength=self.n)
        degree += np.bincount(self.j, w, minlength=self.n)
        return Product(self, w, degree), degree


class Product:
    """Apply the weighted Laplacian without constructing a new CSR each step."""
    def __init__(self, edges, w, degree):
        self._degree = degree
        self.shape = (edges.n, edges.n)
        self.edges, self.w = edges, w

    def __matmul__(self, v):
        e = self.edges
        out = np.zeros(v.shape)
        if self.w.shape != e.i.shape:
            raise ValueError('Inconsistent edge weights')
        if e.lib.edge_product(*e._args(v), self.w, np.ascontiguousarray(v, float), out):
            raise ValueError('Bad graph endpoints')
        return out

    def diagonal(self):
        return self._degree.copy()

    def toarray(self):
        return self @ np.eye(self.edges.n)
