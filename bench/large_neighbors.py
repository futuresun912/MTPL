"""Train-fitted projected index for exact Euclidean candidate pruning."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


class ProjectedIndex:
    """Retrieve promising neighbors, then certify the cutoff in full space.

    An orthogonal projection is non-expansive. An upper bound on the
    full-space kth distance is obtained by scoring any k candidates. All
    true neighbors must lie within this radius in projected coordinates.
    Only the index uses reduced coordinates. The final distances use all
    features. This implementation expects standardized shared designs.
    """
    def __init__(self,x,rank=7):
        self.x = x
        self.basis = np.linalg.eigh(x.T@x)[1][:,-rank:]
        self.index = cKDTree(x@self.basis)
        self.scale = max(1.,float(np.max(np.linalg.norm(x,axis=1))))

    def query(self,z,k,eps=0.,workers=1):
        if eps!=0.:
            raise ValueError('Only exact queries are supported')
        count = min(len(self.x),max(k,24))
        proj = z@self.basis
        approx,idx = self.index.query(proj,count,workers=workers)
        ids = np.empty((len(z),k),dtype=np.intp)
        dist = np.empty((len(z),k))
        for start in range(0,len(z),512):
            b = slice(start,start+512)
            delta = self.x[idx[b]]-z[b,None,:]
            sq = np.einsum('ijk,ijk->ij',delta,delta)
            order = np.argsort(sq,axis=1)[:,:k]
            ids[b] = np.take_along_axis(idx[b],order,axis=1)
            dist[b] = np.sqrt(np.take_along_axis(sq,order,axis=1))
        margin = 1e-11*(self.scale+np.linalg.norm(z,axis=1))
        expand = np.flatnonzero(approx[:,-1] <= dist[:,-1]+margin)
        for start in range(0,len(expand),64):
            batch = expand[start:start+64]
            candidates = self.index.query_ball_point(
                proj[batch],dist[batch,-1]+margin[batch],workers=workers)
            for row,group in zip(batch,candidates):
                group = np.asarray(group,dtype=np.intp)
                raw = cdist(z[row:row+1],self.x[group])[0]
                selected = np.argsort(raw)[:k]
                ids[row] = group[selected]
                dist[row] = raw[selected]
        return dist,ids

    def query_ball_point(self,z,radius,**kwargs):
        # Candidate superset only. The caller rechecks exact full distances.
        margin = 1e-11*(self.scale+np.linalg.norm(z,axis=1))
        return self.index.query_ball_point(z@self.basis,radius+margin,**kwargs)
