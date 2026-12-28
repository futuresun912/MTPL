"""Optional O(E) working space for graph distances and matrix products."""
import ctypes as ct
import numpy as np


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
