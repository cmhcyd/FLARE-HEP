"""Fixed-size conditional scans and independent efficiency controls at known truth."""
import argparse
import json
from pathlib import Path

import numpy as np

from flare_hep.utils import modeling_bias as mb


def scan(rng, reps, seed):
    def sample(n, pure):
        sig = np.ones(n, bool) if pure else rng.random(n) < .25
        region = rng.random(n) < np.where(sig, .6, .4)
        peak = rng.random(n) < np.where(sig, .8, np.where(region, .35, .1))
        cols = dict(__group__=np.arange(n), x=region.astype(int), mass=peak.astype(int),
                    score=rng.random(n))
        return cols, cols['score'] < np.where(sig, .8, .6)

    def estimate(n, response, p):
        # Eliminate free regional background rates using a peak-minus-sideband contrast.
        denom = (response[:,1]-p*response.sum(1)).sum()
        if denom <= 0:
            return None
        value = (n[:,1]-p*n.sum(1)).sum()/denom
        b = n.sum(1)-value*response.sum(1)
        if (b < 0).any() or value < 0:
            return None
        return value, b[:,None]*np.column_stack([1-p,p])

    def fit(edges, n, response):
        return estimate(n, response, np.array([.2]) if len(n)==1 else np.array([.1,.35]))

    def wrong(edges, n, response):
        return estimate(n, response, np.full(len(n), .15))

    r = mb.conditional_fit(sample(1200, False), sample(1500, True), observable='mass', score='score',
        edges=[0,.5,1], score_edges=[0,.5,1], partitions={'split':('x',[.5])},
        models={'matched':fit, 'wrong':wrong}, reps=reps, seed=seed)
    return [r['scans'][s]['fits'][m]['bootstrap'] for s,m in r['joint']['order']], r['joint']


def calibration(rng, reps, seed):
    passed = {role:rng.random(600)<p for role,p in [('signal',.75),('data',.65),('mc',.75)]}
    # 1000 fixed trials, each contributes one selected signal with probability 0.3*0.65.
    passed['obs'] = rng.random(1000)<.195
    def measure(mult):
        def sample(k):
            return [mult[k] @ passed[k]], [mult[k].sum()]
        eff = mb.calibrated_efficiency(sample('signal'),sample('data'),sample('mc'))
        raw = mult['obs'] @ passed['obs']
        return {k:(raw,eff[k]) for k in ('nominal','corrected')}
    r = mb.paired_bootstrap({k:np.arange(len(a)) for k,a in passed.items()}, measure, reps=reps, seed=seed)
    return [dict(value=row['corrected'], error=row['error']) for row in r['selections'].values()]


def run(toys=300, reps=149, seed=3686):
    truth = 300
    names = ['inclusive','inclusive_wrong','split','split_wrong','uncalibrated','calibrated']
    values = []
    for stream in np.random.SeedSequence(seed).spawn(toys):
        gen, boot, control, paired = stream.spawn(4)
        rows, joint = scan(np.random.default_rng(gen), reps, boot)
        rows += calibration(np.random.default_rng(control), reps, paired)
        residual = np.array([r['value'] for r in rows],float)-truth
        errors = np.array([r['error'] for r in rows],float)
        valid = np.isfinite(residual) & (errors > 0)
        if joint['simultaneous95'] is None or not valid.all():
            raise RuntimeError('failed trial; do not silently filter coverage')
        values.append((residual, residual/errors, np.abs(residual[:4]) <= joint['simultaneous95']))
    delta, pull, covered = map(np.array,zip(*values))
    return dict(toys=toys,reps=reps,seed=seed,truth=truth,
        results={name:dict(bias=delta[:,i].mean(), bias_se=delta[:,i].std(ddof=1)/np.sqrt(toys),
                           pull_width=pull[:,i].std(ddof=1), coverage95=(abs(pull[:,i])<=1.959964).mean())
                 for i,name in enumerate(names)},
        matched_joint_pointwise95=(np.abs(pull[:,[0,2]])<=1.959964).all(axis=1).mean(),
        matched_joint_simultaneous95=covered[:,[0,2]].all(axis=1).mean(),
        all_joint_simultaneous95=covered.all(axis=1).mean())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    report = run()
    with args.output.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(report)
