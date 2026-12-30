"""Offline checks for warm starts, search, replay and held-out label isolation."""
import numpy as np
from fast_models import Graph, fit, objective, start
from tune import experiment, trials


def main():
    rng = np.random.default_rng(101)
    x = rng.normal(size=(35,6))
    x[:,-1] = 1.
    y = [rng.normal(size=len(x)) for _ in range(3)]
    seed = 71
    for method in ('MTPL','MMTPL'):
        g = Graph([x]*3,y,method)
        t = trials('Computer')[0]
        pair = start(g,t.param)
        # Verify the cached sparse pattern against a dense ordered-edge oracle.
        dist = objective(g,*pair,t.param)[1]
        lap,deg = g.laplacian(dist,t.param.fusion,t.param.smooth)
        a = np.zeros(lap.shape)
        a[g.i,g.j] = t.param.fusion*g.w/np.hypot(dist,t.param.smooth)
        a = a+a.T
        np.testing.assert_allclose(deg,a.sum(axis=1))
        np.testing.assert_allclose(lap.toarray(),np.diag(deg)-a)
        for part in ('global','local','full'):
            for steps in (0,1,2):
                d = {}
                coeff,h = fit(g,t.param,part,initial_pair=pair,warm_steps=steps,
                              diagnostics=d)
                assert np.all(np.diff(h)<=0) and np.isfinite(coeff).all()
                assert d['warm_best_step']<=steps and d['warm_objective']<=h[0]
                if part=='global':
                    assert not d['local_nnz']
                if not steps:
                    same,history = fit(g,t.param,part)
                    np.testing.assert_array_equal(same,coeff)
                    np.testing.assert_array_equal(history,h)
        for args in (dict(warm_steps=-1),dict(warm_steps=.5),dict(warm_fraction=0),
                     dict(warm_fraction=1.01)):
            try:
                fit(g,t.param,**args)
            except ValueError:
                continue
            raise AssertionError('Invalid continuation option accepted')
        raw = ([x[:,:-1]]*3,[v.copy() for v in y])
        def run():
            return experiment(raw,method,'Computer',method,seed,2,('full','global','local'))
        rows,search = run()
        if method == 'MMTPL':
            from unittest.mock import patch
            import tune
            with patch.object(tune,'fit',wraps=fit) as fits:
                cached,_ = run()
                assert fits.call_count == len(search)
            off,_ = experiment(raw,method,'Computer',method,seed,2,
                               ('full','global','local'),reuse_bytes=0)
            for a,b in zip(cached,off,strict=True):
                assert a['reused']==1 and b['reused']==0
                for key in a:
                    if key!='reused' and not key.endswith('_s'):
                        assert a[key]==b[key], key
        else:
            assert not any(v['reused'] for v in rows)
        index = np.random.default_rng(seed)
        cutoff = round((.6+.2 if method=='MTPL' else .7+.2)*len(x))
        for response in raw[1]:
            response[index.permutation(len(x))[cutoff:]] += 100
        changed,repeated = run()
        for a,b in zip(search,repeated,strict=True):
            for key in ('index','init','part','source','validation','warm','factor','fusion','l1',
                        'initial','final','warm_best_step'):
                assert a[key]==b[key],key
        for a,b in zip(rows,changed,strict=True):
            assert a['index']==b['index'] and b['rmse']>a['rmse']+90
            trace = [v for v in search if v['part']==a['part']]
            bank = {'v2':trace[:3],'schedule':trace[3:6],'warm':trace[:8],'optuna':trace}
            assert a['validation']==min(t['validation'] for t in bank[a['stage']])
    print('Passed graph cache, continuation, validation-only selection and replay tests.')


if __name__=='__main__':
    main()
