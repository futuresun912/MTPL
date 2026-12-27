"""Offline numerical and split-isolation checks for both personalized models."""
import numpy as np
from refine import one, trials
from initializers import posterior, tangent_start, speech_metric
from fast_models import Graph, fit, parameters, design, dot, combine


def check_models():
    rng = np.random.default_rng(88)
    x = rng.normal(size=(35, 7))
    x[:, -1] = 1.
    y = [rng.normal(size=len(x)) for _ in range(3)]
    xs = [x]*3
    z = [x[:8]]*3
    # Independent oracle for the one-step empirical Bayes update.
    w = posterior(xs,y,1)
    mu = np.linalg.solve(len(y)*x.T@x + .001*np.eye(7), x.T@sum(y))
    variance = np.mean(np.square(np.concatenate([v-x@mu for v in y])))
    shrinkage = variance/(variance/7+1e-8)
    expected = np.stack([np.linalg.solve(x.T@x + shrinkage*np.eye(7),
                                         x.T@b+shrinkage*mu) for b in y])
    np.testing.assert_allclose(w,expected,atol=1e-10)
    assert np.isfinite(posterior(xs,[np.ones(len(x))]*3)).all()
    assert np.isfinite(speech_metric(xs,[np.arange(len(x))%3]*3)).all()
    p = trials('SARCOS')[0].param
    for method in ('MTPL','MMTPL'):
        g = Graph(xs,y,method)
        pair,ctl = tangent_start(g,p,1.,.03)
        original = [b.copy() for b in pair]
        theta = parameters(g,*pair)
        np.testing.assert_allclose(dot(theta,g.x),ctl(xs),atol=1e-8)
        np.testing.assert_allclose(dot(design(g,pair[0]),combine(g,pair[1])),ctl(xs),atol=1e-8)
        # Multi-output factor reuse and independent designs must agree.
        gu = Graph([x.copy() for _ in y], y, method)
        pair2,ctl2 = tangent_start(gu,p,1.,.03)
        np.testing.assert_allclose(theta,parameters(gu,*pair2),atol=1e-9)
        np.testing.assert_allclose(ctl(z),ctl2(z),atol=1e-9)
        for part in ('global','local','full'):
            theta,h = fit(g,p,part,initial_pair=pair,rate=.5)
            assert np.isfinite(theta).all() and np.all(np.diff(h)<=0)
            if part=='global':
                for block in np.split(theta,3):
                    np.testing.assert_allclose(block-block[0],0.,atol=1e-10)
            for a,b in zip(pair,original):
                np.testing.assert_array_equal(a,b)
        for kwargs in ({'rate':0.},{'rate':1.1},{'initial_pair':(pair[0],pair[1][1:])}):
            try:
                fit(g,p,**kwargs)
            except ValueError:
                continue
            raise AssertionError('Rejected setting was accepted')


def check_splits():
    rng=np.random.default_rng(124)
    for method in ('MTPL','MMTPL'):
        # The 1st column identifies the row. Use the actual split RNG to
        # replace every held-out response without changing training data.
        raw=([rng.normal(size=(40,4)) for _ in range(4)],
             [rng.normal(size=40) for _ in range(4)])
        trial_seed=73
        before=one(raw,method,'Computer',method,trial_seed)
        rng_indices=np.random.default_rng(trial_seed)
        for y in raw[1]:
            idx=rng_indices.permutation(len(y))
            y[idx[32 if method=='MTPL' else 36:]] += 1000
        after=one(raw,method,'Computer',method,trial_seed)
        assert len(before)==len(after)==3
        for a,b in zip(before,after):
            for key in ('grid','trial','part','initial','final','steps','validation'):
                assert a[key]==b[key],key
            assert b['rmse']>900 and a['rmse']<10
            assert float(a['validation'])==min(map(float,a['grid'].split('|')))


if __name__=='__main__':
    check_models()
    check_splits()
    print('Passed posterior, tangent projection, initialization and held-out response checks.')
