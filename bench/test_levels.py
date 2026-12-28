"""Small offline checks for matched ablations, balancing and data separation."""
import numpy as np
from audit_levels import verify
from balance_check import balance
from fast_models import Graph, Params, objective, parameters
from paired_levels import common_start, run


def main():
    rng = np.random.default_rng(630)
    x = rng.normal(size=(40, 4))
    z = np.column_stack((x, np.ones(len(x))))
    y = rng.normal(size=(3, len(x)))
    g = Graph([z]*3, list(y), 'MMTPL')
    w, r = rng.normal(size=(3,5)), rng.normal(size=g.n)
    w[1, -1] = 0.
    a, b = common_start(g, w, r)
    theta = parameters(g, a, b)
    target = w[g.task].copy()
    target[:, -1] += r
    np.testing.assert_allclose(theta, target, atol=1e-13)
    p = Params(1, 0, .2, .25, .25, .01)
    for power in (1., .5):
        graph = g.with_power(power)
        for part in ('full', 'local', 'global'):
            old = b.copy()
            if part == 'global':
                old[g.T:] = 0.
            if part == 'local':
                old[g.T:] += old[g.task]
                old[:g.T] = 0.
            pair, _ = balance(graph, p, (a,b), part)
            np.testing.assert_allclose(parameters(g,*pair), parameters(g,a,old), atol=1e-12)
            assert objective(graph,*pair,p)[0] <= objective(graph,a,old,p)[0]+1e-10
            assert abs(balance(graph,p,pair,part)[1]-1) < 1e-12

    for name in ('Computer','Parkinsons','WQ'):
        seed = 51
        state = np.random.default_rng(seed)
        altered = y.copy()
        for i in range(3):
            if not i or name!='WQ':
                test = state.permutation(len(x))[36:]
            altered[i,test] += 90
        rows, trials = run(([x]*3, list(y)),name,seed,1)
        other, history = run(([x]*3, list(altered)),name,seed,1)
        for u, v in zip(trials, history, strict=True):
            assert all(u[k]==v[k] for k in u if k != 'fit_s')
        for u, v in zip(rows, other, strict=True):
            assert u['trial']==v['trial'] and v['rmse']>u['rmse']+80
        verify(rows, trials, [seed], 9, False)
        try:
            verify(rows, trials[:-1], [seed], 9, False)
        except ValueError:
            pass
        else:
            raise AssertionError('Incomplete study accepted')
    print('Matched levels, balancing, validation and isolation checks passed.')


if __name__=='__main__':
    main()
