"""Independent ROOT role checks and grouped, out-of-fold sample discrimination."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import uproot

from .identity import file_sha256
from .bias_samples import key_diagnostics


def audit_sources(samples, *, tree, event_keys, step_size=50000):
    """Check cross-role event reuse without loading candidate features into memory."""
    if len(samples) < 2 or not event_keys or isinstance(event_keys, str) or len(set(event_keys)) != len(event_keys):
        raise ValueError('require separate roles and distinct event keys')
    sources, seen, summary = [], set(), {}
    with TemporaryDirectory() as tmp, closing(sqlite3.connect(Path(tmp)/'events.db')) as db:
        db.execute('CREATE TABLE events (k TEXT PRIMARY KEY, role INTEGER) WITHOUT ROWID')
        db.execute('''CREATE TRIGGER overlap BEFORE UPDATE ON events WHEN NEW.role != OLD.role
                      BEGIN SELECT RAISE(ABORT,'event overlap between roles'); END''')
        for i, (role, files) in enumerate(samples.items()):
            rows = 0
            first = {}
            constants = set(event_keys)
            for file in files:
                path = Path(file).resolve(strict=True)
                changed = path.stat().st_ctime_ns
                digest = file_sha256(path)
                if digest in seen:
                    raise ValueError('duplicate ROOT input')
                seen.add(digest)
                with uproot.open(path, array_cache=None) as f:
                    t = f[tree]
                    if set(event_keys)-set(t.keys()):
                        raise ValueError('missing event key')
                    for chunk in t.iterate(event_keys, step_size=step_size, library='np'):
                        cols = [chunk[k] for k in event_keys]
                        if any(c.ndim != 1 or c.dtype.kind not in 'iu' for c in cols):
                            raise ValueError('event keys must be scalar integers')
                        for key, col in zip(event_keys,cols):
                            if len(col) and key in constants:
                                value = first.setdefault(key,int(col[0]))
                                if int(col.min()) != value or int(col.max()) != value:
                                    constants.remove(key)
                        keys = zip(*(c.tolist() for c in cols))
                        try:
                            db.executemany('INSERT INTO events VALUES (?,?) ON CONFLICT(k) DO UPDATE SET role=excluded.role',
                                           ((str(k), i) for k in keys))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError(f'event overlap in {role}: {path}') from exc
                        rows += len(cols[0])
                    sources.append(dict(role=role, path=str(path), sha256=digest, entries=int(t.num_entries)))
                if path.stat().st_ctime_ns != changed:
                    raise ValueError('input changed during audit')
            if not rows:
                raise ValueError(f'empty role {role}')
            summary[role] = (rows, sorted(constants))
        for role, count in db.execute('SELECT role,count(*) FROM events GROUP BY role'):
            name = list(samples)[role]
            n, constants = summary[name]
            summary[name] = key_diagnostics(n, count, constants)
    return dict(roles=summary, sources=sources, tree=tree, event_keys=list(event_keys))


def distribution_probe(data, mc, *, features, seed, folds=3, locate=False):
    """Compare two roles from one read_samples call, with equal event weights."""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import roc_auc_score
    from scipy.stats import ks_2samp

    if not features or isinstance(features, str) or '__group__' in features or len(set(features)) != len(features):
        raise ValueError('specify distinct physics features')
    if not isinstance(folds, int) or folds < 2:
        raise ValueError('need at least two folds')
    rng = np.random.default_rng(seed)
    parts = []
    for sample in (data, mc):
        ids = np.asarray(sample['__group__'])
        groups, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
        x = np.column_stack([sample[k] for k in features])
        if ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(groups)<folds or x.shape != (len(ids),len(features)) or not np.isfinite(x).all():
            raise ValueError('need finite scalar features and enough independent groups')
        inv = inv.ravel()
        parts.append((x, groups, rng.permutation(len(groups))[inv] % folds, 1/counts[inv]))
    if np.intersect1d(parts[0][1], parts[1][1]).size:
        raise ValueError('overlap between probe samples')
    x, groups, fold, weights = map(np.concatenate, zip(*parts))
    y = np.arange(len(x)) < len(parts[0][0])
    auc = []
    for i in range(folds):
        test = fold == i
        model = ExtraTreesClassifier(n_estimators=48, min_samples_leaf=5, random_state=seed+i)
        model.fit(x[~test], y[~test], sample_weight=weights[~test])
        score = model.predict_proba(x[test])[:,1]
        auc.append(float(roc_auc_score(y[test], score, sample_weight=weights[test])))
    ks = {k:float(ks_2samp(data[k],mc[k],method='asymp').statistic) for k in features}
    report = dict(seed=seed, groups=len(groups), fold_auc=auc, mean_auc=float(np.mean(auc)), candidate_ks=ks)
    if locate:
        corr = []
        for values, _, _, w in parts:
            centered = values - np.average(values, axis=0, weights=w)
            gram = (centered.T*w) @ centered
            scale = np.sqrt(np.maximum(gram.diagonal(), 0))
            denom = np.outer(scale, scale)
            corr.append(np.divide(gram, denom, out=np.full_like(gram,np.nan), where=denom>0))
        pairs = []
        for i,j in zip(*np.triu_indices(len(features),1)):
            a,b = (float(c[i,j]) for c in corr)
            pairs.append(dict(first=features[i], second=features[j],
                              data=a if np.isfinite(a) else None, mc=b if np.isfinite(b) else None,
                              delta=a-b if np.isfinite(a-b) else None))
        report['pairs'] = sorted(pairs, key=lambda p: -abs(p['delta']) if p['delta'] is not None else 1)
    return report
