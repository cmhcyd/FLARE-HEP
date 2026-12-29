"""Synthetic control transfer, corrected yields and injection with stored scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import uproot

from flare_hep.utils import modeling_bias as mb


def run(out, seed=3686, reps=300, toys=500):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    paths = {}
    # Separate labeled control contamination template and independent signal MC.
    for i, (role, n, ns) in enumerate([
            ('train', 80, 0), ('validation', 80, 0), ('control_data', 3200, 200),
            ('control_mc', 3000, 0), ('contamination', 200, 200),
            ('data', 3400, 400), ('background', 3000, 0), ('signal', 2000, 2000)]):
        signal = np.arange(n) < ns
        shift = .65 if role in ('control_data', 'data') else 0.
        x = rng.normal(np.where(signal, 1., shift))
        y = rng.normal(np.where(signal, .8, -.3 * shift))
        score = 1 / (1 + np.exp(-x - .6*y))
        mass = np.where(signal, rng.normal(0, .36, n), rng.normal(.45*x, 1.1))
        path = out / (role + '.root')
        with uproot.create(path) as f:
            f.mktree('Events', dict(event=np.arange(n)+10000*i, x=x, y=y, mass=mass,
                                    score=score, category=(y > 0).astype(int)))
        paths[role] = [path]
    d, provenance = mb.read_samples(paths, tree='Events', event_keys=['event'],
                                    columns=['x', 'y', 'mass', 'score', 'category'])
    mb.save_split(out/'splits.npz', d, provenance)
    groups = {k: a['__group__'] for k, a in d.items() if k not in ('train', 'validation')}
    coords = {k: np.column_stack([d[k]['x'], d[k]['y']]) for k in groups}
    edges = [[-10, -.5, .5, 1.5, 10], [-10, 0, 10]]
    windows = {'nominal': (.35, .9), 'narrow': (.55, .85)}
    passed = {k: {name: mb.score_window(d[k]['score'], *v) for name, v in windows.items()}
              for k in groups}

    def calibrate(mult):
        def sample(k):
            return coords[k], mult[k], groups[k]
        return mb.control_weights(sample('control_data'), sample('control_mc'), edges=edges,
                                  contamination=sample('contamination'))

    def measure(mult):
        factors = mb.apply_weights(calibrate(mult), coords['background'])
        values = {}
        for name, cut, w in [('nominal', 'nominal', 1.), ('weighted', 'nominal', factors),
                             ('narrow', 'narrow', 1.)]:
            raw = mult['data'] @ passed['data'][cut] - (mult['background'] * w) @ passed['background'][cut]
            eff = mult['signal'] @ passed['signal'][cut] / mult['signal'].sum()
            values[name] = (raw, eff)
        return values

    table = calibrate({k: np.ones(len(v)) for k, v in groups.items()})
    changes = mb.paired_bootstrap(groups, measure, reps=reps, seed=seed+1)
    factors = mb.apply_weights(table, coords['background'])
    bins = np.linspace(-10, 10, 61)

    def hist(role, w):
        return np.histogram(d[role]['mass'], bins, weights=passed[role]['nominal'] * w)[0]

    bg, varied, sig = hist('background', 1.), hist('background', factors), hist('signal', 1.)
    # Example external linear fit, with floating signal and background normalizations.
    projection = np.linalg.pinv(np.column_stack([sig / sig.sum(), bg / bg.sum()]))[0]

    def fit(counts):
        return projection @ counts, np.sqrt(projection**2 @ counts)

    closure = mb.injection_closure(bg, varied, sig, fit, injected=120, toys=toys, seed=seed+2)
    def fitted(mult):
        factors = mb.apply_weights(calibrate(mult), coords['background'])
        result = {}
        for key, cut, factor in [('nominal', 'nominal', 1.), ('weighted', 'nominal', factors),
                                 ('narrow', 'narrow', 1.)]:
            def shape(role, scale=1.):
                return np.histogram(d[role]['mass'], bins,
                                    weights=mult[role]*passed[role][cut]*scale)[0]
            signal, background = shape('signal'), shape('background', factor)
            if not signal.sum() or not background.sum():
                return None
            design = np.column_stack([signal/signal.sum(), background/background.sum()])
            yields, _, rank, _ = np.linalg.lstsq(design, shape('data'), rcond=None)
            if rank != 2:
                return None
            result[key] = (yields[0], signal.sum()/mult['signal'].sum())
        return result

    fit_changes = mb.paired_bootstrap(groups, fitted, reps=reps, seed=seed+1)
    # Test transfer of the original mass shape, allowing its normalization to float.
    reference = np.histogram(d['background']['mass'], bins)[0]
    sculpt = mb.sculpting(d['background']['mass'], d['background']['score'], passed['background'],
                          edges=bins, score_edges=np.linspace(0, 1, 21),
                          fit=lambda edges, n: reference*(n.sum()/reference.sum()))
    ctrl = (d['control_mc'], passed['control_mc']['nominal'], np.ones(len(d['control_mc']['x'])))
    diagnostics = {k: mb.background_diagnostics(ctrl, (d['background'], passed['background']['nominal'], w),
                                               axes=['mass'], edges=bins, seed=seed)
                   for k, w in [('nominal', np.ones_like(factors)), ('weighted', factors)]}
    result = dict(seed=seed, windows=windows, provenance=provenance, weights=table,
                  yields=changes, fit_yields=fit_changes, sculpting=sculpt,
                  closure=closure, diagnostics=diagnostics)
    (out/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=3686)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.seed)['yields'], indent=2))
