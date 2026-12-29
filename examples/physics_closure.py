"""Known-truth stress tests for frozen selections, not experiment data."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from flare_hep.utils import modeling_bias as mb


def metrics(rows, truth, toys):
    out = dict(valid=len(rows), failure_rate=1-len(rows)/toys)
    if len(rows) < 2:
        return out
    estimate, error = np.asarray(rows).T
    residual = estimate-truth
    pull = residual/error
    out.update(bias=residual.mean(), bias_se=residual.std(ddof=1)/np.sqrt(len(rows)),
               relative_bias=residual.mean()/truth if truth else None,
               rmse=np.sqrt(np.mean(residual**2)), pull_mean=pull.mean(), pull_width=pull.std(ddof=1))
    for level in (68, 95):
        p = np.mean(np.abs(pull) <= norm.ppf(.5+level/200))
        out[f'coverage_{level}'] = p
        out[f'mcse_{level}'] = np.sqrt(p*(1-p)/len(rows))
    return out


def run(toys=1000, seed=3686):
    if toys < 2:
        raise ValueError('need at least two toys')
    rng = np.random.default_rng(seed)
    result = {}
    xy = np.array([[0,0],[0,1],[1,0],[1,1]])
    base = np.full(4, .25)
    pass_prob = np.array([.1,.2,.25,.85])
    mixture = np.array([.1,.2,.25,.45])
    scenarios = dict(null=base, marginal=[.15,.15,.35,.35], correlation=[.4,.1,.1,.4],
                     mixture=mixture, efficiency=base, sparse=base, repeated=base)
    for name, fractions in scenarios.items():
        rows = {'nominal':[], 'x':[], 'xy':[]}
        eff = .65 if name == 'efficiency' else .75
        ctrl = 12 if name == 'sparse' else 4000
        copies = 2 if name == 'repeated' else 1
        def sample(counts):
            groups = np.repeat(np.arange(counts.sum()), copies)
            return np.repeat(xy, counts*copies, axis=0), np.full(len(groups), 1/copies), groups
        for _ in range(toys):
            data = rng.poisson(400*eff+1000*np.dot(fractions, pass_prob))
            mc = rng.poisson(1000*base*pass_prob)
            d = sample(rng.poisson(ctrl*np.array(fractions)))
            b = sample(rng.poisson(ctrl*base))
            for method, records in rows.items():
                w, dw = np.ones(4), np.zeros(4)
                if method != 'nominal':
                    dim = 1 if method == 'x' else 2
                    if not len(d[1]) or not len(b[1]):
                        continue
                    try:
                        t = mb.control_weights((d[0][:,:dim], *d[1:]), (b[0][:,:dim], *b[1:]),
                                               edges=[[-.5,.5,1.5]]*dim)
                    except mb.InsufficientControl:
                        continue
                    # A shared 1D factor correlates both y cells within x.
                    w, dw = np.array(t['ratio']), np.array(t['error'])
                counts = mc.reshape(len(w), -1).sum(1)
                var = data + counts @ w**2 + np.sum((counts*dw)**2)
                records.append(((data-counts@w)/.75, np.sqrt(var)/.75))
        result[name] = {k:metrics(v,400,toys) for k,v in rows.items()}

    # Independent background shapes with the same integral. Fit a free normalization.
    x = np.linspace(-1,1,21)
    sig = np.exp(-.5*(x/.18)**2)
    sig /= sig.sum()
    flat = np.full(len(x), 100.)
    curved = flat*(1+.7*(np.mean(x*x)-x*x))
    for name, template in [('misspecified',flat), ('specified',curved)]:
        projection = np.linalg.pinv(np.column_stack([sig, template/template.sum()]))[0]
        fitted = []
        def fit(n):
            pair = projection@n, np.sqrt(projection**2@n)
            fitted.append(pair)
            return pair
        out = mb.injection_closure(curved, curved, sig, fit, injected=120, toys=toys, seed=seed+1)
        result[name] = {}
        for offset, key, truth in [(0,'injection',120), (2,'zero_injection',0)]:
            summary = metrics(fitted[offset::4], truth, toys)
            assert np.isclose(summary['bias'], out[key]['nominal']['bias'])
            result[name][key] = summary
    return dict(seed=seed, toys=toys, results=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--toys', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=3686)
    args = parser.parse_args()
    report = run(args.toys, args.seed)
    with args.output.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
