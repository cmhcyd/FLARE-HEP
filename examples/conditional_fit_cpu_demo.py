"""Frozen-score CPU demonstration with a joint extended Poisson likelihood."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from flare_hep.utils import modeling_bias as mb


def likelihood(edges, counts, response, degree=1):
    # Independent nonnegative Bernstein coefficients per region, one common yield.
    x = np.linspace(0, 1, counts.shape[1])
    shapes = np.array([x**k*(1-x)**(degree-k) for k in range(degree+1)])
    shapes /= shapes.sum(axis=1, keepdims=True)
    design = np.vstack([response.ravel(), np.kron(np.eye(len(counts)), shapes)])
    y = counts.ravel()
    def objective(p):
        mu = p @ design
        return mu.sum()-y @ np.log(mu), design @ (1-y/mu)
    start = np.r_[.2*y.sum()/response.sum(), np.repeat(.8*counts.sum(1)/(degree+1), degree+1)]
    fit = minimize(objective, start, jac=True, method='L-BFGS-B',
                   bounds=[(1e-8, None)]*len(start), options={'ftol': 1e-12})
    if not fit.success:
        return None
    return fit.x[0], (fit.x[1:] @ design[1:]).reshape(counts.shape)


def run(directory, reps=200):
    samples, _ = mb.read_samples({r:[Path(directory)/(r+'.root')] for r in ('data','signal')},
                                 tree='Events', event_keys=['event'], columns=['x','y','mass','score'])
    def frozen(c):
        return c, mb.score_window(c['score'], .35, .9, region=np.abs(c['mass']) <= 2)
    return mb.conditional_fit(frozen(samples['data']), frozen(samples['signal']),
        observable='mass', score='score', edges=np.linspace(-2,2,21), score_edges=np.linspace(0,1,11),
        partitions={'x0': ('x', [0]), 'x1': ('x', [1]), 'combined': ('x - 0.5*y', [0,1])},
        models={'linear':likelihood, 'quadratic':lambda *a: likelihood(*a, degree=2)},
        reps=reps, seed=3686)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = run(args.directory)
    with (args.directory/'conditional.json').open('x') as f:
        json.dump(report, f, allow_nan=False, indent=2)
