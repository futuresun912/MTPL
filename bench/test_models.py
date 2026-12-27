"""Small deterministic checks for the Python experiments and native accelerator."""
from confirm import plans
import numpy as np
from fast_models import Graph, start, fit, objective, design, combine, queries
from fast_models import predict, native_predict, metrics, neighbors
from large import train, neighbors as shared_neighbors


def main():
    rng = np.random.default_rng(30270)
    x = rng.normal(size=(37,5))
    x[:, -1] = 1
    x[1:8]=x[0]
    y = [rng.normal(size=len(x)) for _ in range(3)]
    i,j,d = neighbors(x,x,5,True)
    assert np.sum(i==0)==7 and not (i==j).any()
    for method in ('MTPL','MMTPL'):
        g = Graph([x]*3,y,method)
        p = plans('SARCOS')[0]
        a,f = start(g,p)
        v = objective(g,a,f,p)[0]
        w = np.zeros((len(f),len(f)))
        w[g.i,g.j] = g.w
        tv = (w*np.linalg.norm(f[:,None]-f[None,:],axis=2)).sum()
        loss = np.linalg.norm(np.sum(design(g,a)*combine(g,f),axis=1)-g.y)**2
        if method=='MMTPL':
            fa = sum(np.linalg.norm(z) for z in a.T)
        else:
            base = np.sum(a,axis=0)/4
            fa = np.linalg.norm(base)**2+np.linalg.norm(a-base)**2
        assert np.isclose(v,loss+p.l1*np.sum(abs(f))+p.fusion*tv+p.factor*fa)
        for mode in ('global','local','full'):
            th,h = fit(g,p,mode)
            assert (np.diff(h)<=0).all()
            if mode=='global':
                for block in np.split(th,3):
                    assert np.allclose(block,block[0])
        q = queries(g,[x[:9]]*3)
        np.testing.assert_allclose(native_predict(th,q),predict(th,q),atol=2e-6)
    edges=shared_neighbors(x,x,True)
    m,u,b,h2=train(x,y,edges,p)
    ref = np.vstack([ai*(ui+bi) for ai,ui,bi in zip(m,u,b)])
    np.testing.assert_allclose(ref,th,atol=1e-9)
    np.testing.assert_allclose(h2,h,rtol=1e-10)
    values = metrics([np.array([1.,1.]),np.array([0.,2.])],np.array([1.,2.,1.,1.]))
    assert values['undefined']==1 and values['nmse']==.5 and values['mae']==.75
    print('Passed objective, tie, native prediction, streaming and metric checks.')


if __name__=='__main__':
    main()
