"""Propagate control-sample discrepancies through frozen selections, without training."""
import numpy as np

from .bias_closure import injection_closure
from .bias_samples import read_samples, score_window
from .evaluate import _composition
from .event_weights import constant_per_event
from .shape_probe import fit_probes, score_probes
from .split_manifest import audit_split, save_split
from .expressions import evaluate_expression


def _cells(x, edges):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[1] != len(edges) or not np.isfinite(x).all():
        raise ValueError('expected finite coordinates, one column per axis')
    indices = []
    for col, bins in zip(x.T, edges):
        if np.any((col < bins[0]) | (col > bins[-1])):
            raise ValueError('coordinates outside control support')
        indices.append(np.searchsorted(bins[1:-1], col, side='right'))
    return np.ravel_multi_index(indices, tuple(len(e)-1 for e in edges))


def _groups(ids):
    ids = np.asarray(ids)
    if ids.ndim != 1 or not ids.size or ids.dtype.kind not in 'iu':
        raise ValueError('expected a nonempty vector of integer event keys')
    return np.unique(ids, return_inverse=True)[1].ravel()


def mc_templates(groups, views, *, edges):
    """Joint weighted histograms for aligned MC rows under independent Poisson event draws."""
    from scipy.sparse import csr_matrix

    ids = _groups(groups)
    edges = np.asarray(edges, float)
    if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or (np.diff(edges) <= 0).any():
        raise ValueError('expected finite increasing bin edges')
    if not views or any(not isinstance(k, str) or not k for k in views):
        raise ValueError('provide named MC selections')
    width = len(edges)-1
    rows, bins, weights = [], [], []
    for i, (x, mask, w) in enumerate(views.values()):
        x, mask, w = np.asarray(x), np.asarray(mask), np.asarray(w, float)
        if mask.dtype != bool or any(a.shape != ids.shape for a in (x, mask, w)):
            raise ValueError('expected aligned values, boolean selection and row weights')
        if not np.isfinite(w[mask]).all():
            raise ValueError('nonfinite selected weight')
        rows.append(ids[mask])
        bins.append(i*width + _cells(x[mask], [edges]))
        weights.append(w[mask])
    # Combine all candidates of the same event before taking second moments.
    a = csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(bins))),
                   shape=(int(ids.max())+1, len(views)*width))
    cov = (a.T @ a).toarray()
    return dict(order=list(views), edges=edges.tolist(), groups=a.shape[0],
                sumw=np.asarray(a.sum(axis=0)).reshape(-1,width).tolist(),
                error=np.sqrt(cov.diagonal()).reshape(-1,width).tolist(), covariance=cov.tolist())


def _hist(sample, edges, size):
    x, weights, groups = sample
    cell = _cells(x, edges)
    g = _groups(groups)
    w = np.asarray(weights, dtype=float)
    if w.shape != cell.shape or g.shape != w.shape or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('expected aligned nonnegative finite weights and groups')
    # Sum candidates of one event in each bin before squaring.
    pairs, inv = np.unique(g * size + cell, return_inverse=True)
    event_w = np.bincount(inv.ravel(), weights=w)
    return (np.bincount(cell, weights=w, minlength=size),
            np.bincount(pairs % size, weights=event_w**2, minlength=size))


class InsufficientControl(ValueError):
    """An unphysical numerator or unsupported denominator in a control bin."""


def control_weights(data, background, *, edges, contamination=None, min_neff=None):
    """Each independent sample is (coordinates, weights, group_ids) at common exposure."""
    edges = [np.asarray(e, dtype=float) for e in edges]
    if len(edges) not in (1, 2) or any(e.ndim != 1 or len(e) < 2 or
            not np.isfinite(e).all() or not (np.diff(e) > 0).all() for e in edges):
        raise ValueError('provide one or two sets of finite increasing edges')
    size = int(np.prod([len(e)-1 for e in edges]))
    d, vd = _hist(data, edges, size)
    b, vb = _hist(background, edges, size)
    if contamination is not None:
        c, vc = _hist(contamination, edges, size)
        d -= c
        vd += vc
    if (b <= 0).any() or (d < 0).any():
        raise InsufficientControl('empty MC or negative subtracted control bin; revisit binning')
    ratio = d / b
    neff = b**2 / vb
    net = np.divide(d**2, vd, out=np.zeros_like(d), where=vd>0)
    if min_neff is not None:
        if not np.isfinite(min_neff) or min_neff <= 0:
            raise ValueError('min_neff must be positive and finite')
        weak = np.flatnonzero(np.minimum(net, neff) < min_neff)
        if len(weak):
            raise InsufficientControl(f'insufficient effective counts in bins {weak.tolist()}')
    return dict(edges=[e.tolist() for e in edges], ratio=ratio.tolist(),
                error=(np.sqrt(vd + ratio**2 * vb) / b).tolist(),
                mc_neff=neff.tolist(), net_neff=net.tolist(), max_factor=float(ratio.max()),
                subtracted=d.tolist(), background=b.tolist())


def calibrated_efficiency(signal, control_data, control_mc):
    """Transfer per-bin control scale factors. Each argument is (passed, total)."""
    counts = np.asarray([signal, control_data, control_mc], dtype=float)
    if counts.ndim != 3 or counts.shape[1] != 2 or not counts.shape[2] or not np.isfinite(counts).all():
        raise ValueError('provide aligned finite pass and total vectors')
    passed, total = counts[:,0], counts[:,1]
    if (passed < 0).any() or (passed > total).any():
        raise ValueError('invalid pass or total counts')
    if total[0].sum() <= 0 or (total[1:] <= 0).any() or (passed[2] <= 0).any():
        raise InsufficientControl('undefined control efficiency or signal denominator')
    factors = (passed[1]/total[1])/(passed[2]/total[2])
    corrected = passed[0]*factors
    if (corrected > total[0]).any() or not corrected.sum():
        raise InsufficientControl('unphysical corrected efficiency; check transfer')
    return dict(scale_factors=factors.tolist(), nominal=float(passed[0].sum()/total[0].sum()),
                corrected=float(corrected.sum()/total[0].sum()))


def _joint(names, draws):
    # Pairwise deletion can produce an indefinite covariance matrix.
    valid = draws[np.isfinite(draws).all(axis=1)]
    out = dict(order=names, valid=len(valid), covariance=None, simultaneous95=None)
    if len(valid) >= 2:
        out['covariance'] = np.cov(valid.T).tolist()
        sd = valid.std(axis=0, ddof=1)
        z = np.divide(valid-valid.mean(axis=0), sd, out=np.zeros_like(valid), where=sd>0)
        out['simultaneous95'] = (sd*np.quantile(abs(z).max(axis=1), .95)).tolist()
    return out


def apply_weights(table, x):
    """Return per-row factors; multiply the existing nominal weights by these."""
    return np.asarray(table['ratio'])[_cells(x, [np.asarray(e) for e in table['edges']])]


def _multiplicities(ids, rng):
    mult = {}
    for k, v in ids.items():
        n = int(v.max()) + 1
        mult[k] = np.bincount(rng.integers(n, size=n), minlength=n)[v]
    return mult


def paired_bootstrap(groups, measure, *, reps, seed):
    """measure(multiplicities) returns {name: (raw_yield, efficiency)} or None on failure."""
    if not isinstance(reps, int) or reps < 2:
        raise ValueError('need at least two bootstrap replicates')
    ids = {k: _groups(v) for k, v in groups.items()}
    rng = np.random.default_rng(seed)
    point = measure({k: np.ones(len(v), dtype=int) for k, v in ids.items()})
    if not ids or not point or 'nominal' not in point or len(point) < 2:
        raise ValueError('need samples and successful nominal and alternative fits')
    names = list(point)

    def corrected(values):
        if set(values) != set(names):
            raise ValueError('selection names changed during resampling')
        raw, eff = np.asarray([values[k] for k in names], dtype=float).T
        if not np.isfinite(raw).all() or not ((eff > 0) & (eff <= 1)).all():
            raise ValueError('invalid yield or efficiency')
        return raw / eff

    center = corrected(point)
    draws = []
    for _ in range(reps):
        mult = _multiplicities(ids, rng)
        try:
            values = measure(mult)
        except InsufficientControl:
            continue
        if values is not None:
            draws.append(corrected(values))
    result = {}
    a = np.asarray(draws)
    j = names.index('nominal')
    for i, name in enumerate(names):
        row = dict(corrected=float(center[i]), delta=float(center[i]-center[j]),
                   error=None, delta_error=None, delta_interval=None)
        if len(draws) >= 2:
            diff = a[:, i] - a[:, j]
            row.update(error=float(a[:, i].std(ddof=1)), delta_error=float(diff.std(ddof=1)),
                       delta_interval=np.quantile(diff, [.025, .975]).tolist())
        result[name] = row
    return dict(reps=reps, valid=len(draws), failure_rate=1-len(draws)/reps, selections=result,
                joint=_joint(names, a.reshape(-1,len(names))))


def background_diagnostics(control, evaluation, *, axes, edges, seed):
    """Compare background-only samples. Each tuple: columns, pass mask, weights."""
    cfg = dict(seed=seed, shape_probe=dict(axes=axes, folds=3, selections=['window']))

    def view(sample):
        cols, keep, w = sample
        g = _groups(cols['__group__'])
        keep, w = np.asarray(keep), np.asarray(w, dtype=float)
        if keep.dtype != bool or keep.shape != g.shape or w.shape != g.shape or not np.isfinite(w).all() or (w < 0).any():
            raise ValueError('invalid background decision or weights')
        constant_per_event(cols['category'], g)
        return (np.zeros(len(g), bool), g, {'nominal': w}, None, None, cols), {'window': keep}

    dev, cuts = view(control)
    ev, test = view(evaluation)
    probes, _ = fit_probes(cfg, dev, cuts)
    rows = score_probes(cfg, ev, test, probes)
    cols = ev[-1]
    composition = _composition(cols[axes[0]], edges, cols['category'], ~ev[0],
                               test['window'], ev[2]['nominal'], False)
    return dict(composition=list(composition), probe=next(r for r in rows if r['category']=='background'))


def sculpting(values, scores, selections, *, edges, score_edges, weights=None, fit=None):
    """Weighted background shapes; fit(edges, counts) returns expected bin yields or None."""
    values, scores = np.asarray(values, float), np.asarray(scores, float)
    edges, score_edges = np.asarray(edges, float), np.asarray(score_edges, float)
    w = np.ones_like(values) if weights is None else np.asarray(weights, float)
    if values.ndim != 1 or scores.shape != values.shape or w.shape != values.shape or (w < 0).any() or not np.isfinite([values, scores, w]).all():
        raise ValueError('expected aligned finite observations and nonnegative weights')
    for e, x in [(edges, values), (score_edges, scores)]:
        if e.ndim != 1 or len(e) < 2 or not np.isfinite(e).all() or (np.diff(e) <= 0).any():
            raise ValueError('invalid histogram edges')
        _cells(x, [e])
    if len(edges) < 4 or 'before' in selections:
        raise ValueError('need at least three observable bins; before is reserved')
    centers = (edges[1:]+edges[:-1])/2
    result = {}
    for name, mask in {'before': np.ones(len(w), bool), **selections}.items():
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != w.shape or w[mask].sum() <= 0:
            raise ValueError('need a nonempty weighted selection')
        counts = np.histogram(values[mask], edges, weights=w[mask])[0]
        density = counts / counts.sum() / np.diff(edges)
        curve = 2*np.diff(np.diff(density)/np.diff(centers))/(centers[2:]-centers[:-2])
        if name == 'before':
            reference = curve
        hist = np.histogram(scores[mask], score_edges, weights=w[mask])[0]
        row = dict(counts=counts.tolist(), score_fraction=(hist/hist.sum()).tolist(),
                   curvature=curve.tolist(), delta_curvature=(curve-reference).tolist())
        if fit is not None:
            expected = fit(edges.copy(), counts.copy())
            row['fit_ok'] = expected is not None
            if expected is not None:
                mu = np.asarray(expected, float)
                if mu.shape != counts.shape or not np.isfinite(mu).all() or (mu < 0).any() or mu.sum() <= 0:
                    raise ValueError('fit must return finite nonnegative expected counts')
                row.update(expected=mu.tolist(), residual=(counts-mu).tolist(),
                           shape_tv=float(.5*np.abs(counts/counts.sum()-mu/mu.sum()).sum()))
        result[name] = row
    return dict(edges=edges.tolist(), score_edges=score_edges.tolist(), selections=result)


def conditional_fit(data, signal, *, observable, score, edges, score_edges, partitions,
                    models, reps, seed):
    """Scan complementary regions. Each input is (columns, frozen Boolean mask).

    Each model callback receives (bin_edges, observed, signal_response) and returns
    (shared_preselection_yield, expected_background_matrix) or None on failure.
    """
    if not partitions or not models or not isinstance(reps, int) or reps < 2:
        raise ValueError('provide partitions, fit models and at least two replicates')
    edges, score_edges = np.asarray(edges, float), np.asarray(score_edges, float)
    for bins in (edges, score_edges):
        if bins.ndim != 1 or len(bins) < 2 or not np.isfinite(bins).all() or (np.diff(bins) <= 0).any():
            raise ValueError('invalid fit or score bins')
    scans = {'inclusive': (None, [])}
    for name, (expr, bounds) in partitions.items():
        b = np.asarray(bounds, float)
        if name == 'inclusive' or b.ndim != 1 or not b.size or not np.isfinite(b).all() or (np.diff(b) <= 0).any():
            raise ValueError('use increasing finite boundaries; inclusive is reserved')
        scans[name] = (expr, b.tolist())

    ids, masks, cells, hist = {}, {}, {}, {}
    nbin = len(edges)-1
    for role, (cols, mask) in enumerate((data, signal)):
        ids[role] = _groups(cols['__group__'])
        keep = masks[role] = np.asarray(mask)
        if keep.dtype != bool or keep.shape != ids[role].shape or not keep.any():
            raise ValueError('expected aligned nonempty frozen selection')
        def selected(expr):
            x = np.asarray(evaluate_expression(expr, cols, float_arithmetic=True))
            if x.shape != keep.shape or not np.isfinite(x[keep]).all():
                raise ValueError(f'invalid selected coordinates: {expr}')
            return x[keep]
        obs = _cells(selected(observable), [edges])
        score_bin = _cells(selected(score), [score_edges])
        for name, (expr, bounds) in scans.items():
            region = np.searchsorted(bounds, selected(expr), side='right') if bounds else np.zeros_like(obs)
            cells[role, name] = region*nbin + obs
            width = len(score_edges)-1
            hist[role, name] = np.bincount(region*width+score_bin,
                minlength=(len(bounds)+1)*width).reshape(-1, width).tolist()

    report = {k: dict(expression=e, boundaries=b, data_scores=hist[0,k], signal_scores=hist[1,k], fits={})
              for k, (e, b) in scans.items()}
    def evaluate(mult, central=False):
        estimates = {}
        for name, (_, bounds) in scans.items():
            def counts(role):
                return np.bincount(cells[role, name], weights=mult[role][masks[role]],
                                   minlength=(len(bounds)+1)*nbin).reshape(-1, nbin)
            obs, response = counts(0), counts(1)/mult[1].sum()
            if central:
                report[name].update(observed=obs.tolist(), acceptance=response.sum(1).tolist())
            for model, fit in models.items():
                key = name, model
                fitted = fit(edges.copy(), obs.copy(), response.copy()) if response.sum() else None
                if fitted is None:
                    estimates[key] = np.nan
                    if central:
                        report[name]['fits'][model] = dict(shared=None)
                    continue
                value, bg = fitted
                value, bg = float(value), np.asarray(bg, float)
                if bg.shape != obs.shape or not np.isfinite(bg).all() or (bg < 0).any() or not np.isfinite(value):
                    raise ValueError('invalid shared yield or regional background prediction')
                mu = value*response + bg
                if (mu < 0).any() or ((mu == 0) & (obs > 0)).any():
                    raise ValueError('invalid fitted expectations; return None for failed fits')
                estimates[key] = value
                if central:
                    dev = mu-obs
                    nz = obs > 0
                    dev[nz] += obs[nz]*np.log(obs[nz]/mu[nz])
                    report[name]['fits'][model] = dict(shared=value, background=bg.tolist(),
                        signal=(value*response.sum(1)).tolist(), deviance=(2*dev.sum(1)).tolist())
        return estimates

    point = evaluate({r: np.ones(len(g)) for r,g in ids.items()}, central=True)
    draws = {key: np.empty(reps) for key in point}
    rng = np.random.default_rng(seed)
    for i in range(reps):
        for key, value in evaluate(_multiplicities(ids, rng)).items():
            draws[key][i] = value

    def summary(value, samples):
        valid = samples[np.isfinite(samples)]
        return dict(value=float(value) if np.isfinite(value) else None, valid=len(valid),
                    failure_rate=1-len(valid)/reps,
                    error=float(valid.std(ddof=1)) if len(valid)>1 else None)

    reference = next(iter(models))
    for key, value in point.items():
        name, model = key
        row = report[name]['fits'][model]
        row['bootstrap'] = summary(value, draws[key])
        for field, base in [('partition_shift', ('inclusive', model)), ('model_shift', (name, reference))]:
            row[field] = summary(value-point[base], draws[key]-draws[base])
    return dict(scans=report, reference_model=reference, reps=reps, seed=seed,
                joint=_joint(list(point), np.column_stack(list(draws.values()))),
                edges=edges.tolist(), score_edges=score_edges.tolist(), score=score, observable=observable)
