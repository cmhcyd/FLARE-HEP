"""Fingerprint supervised inference artifacts and align candidate scores."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import uproot


from .identity import file_sha256 as _digest


def _sidecar(root, sidecar=None):
    return Path(sidecar) if sidecar is not None else Path(str(root) + '.provenance.json')


def input_fingerprints(paths):
    return [dict(path=str(path), sha256=_digest(path)) for path in paths]


def _model(run_dir):
    from .supervised import verify_supervised_run
    run = Path(run_dir)
    manifest = verify_supervised_run(run, artifacts_only=True)
    cfg = manifest['config']
    return dict(checkpoints=[item['sha256'] for item in manifest['members']],
                scaler_sha256=manifest['preprocessing']['sha256'], features=cfg['features'],
                config=cfg, environment=manifest.get('environment', {}))


def _model_id(model):
    data = json.dumps(model, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def _write(path, record, mode='w'):
    with path.open(mode, encoding='utf-8') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')


def write_inference_sidecar(root, run_dir, *, inputs=(), step_size=None):
    import torch
    model = _model(run_dir)
    record = dict(schema='flare-model-provenance-v1', origin='local_inference',
                  output_sha256=_digest(root), model=model, model_id=_model_id(model),
                  inputs=list(inputs), inference_environment=dict(python=platform.python_version(),
                  numpy=np.__version__, uproot=uproot.__version__, torch=torch.__version__))
    if step_size is not None:
        record['step_size'] = step_size
    manifest = json.loads((Path(run_dir)/'manifest.json').read_text())
    if 'working_point' in manifest:
        record['threshold'] = manifest['working_point']['threshold']
    path = _sidecar(root)
    _write(path, record)
    return str(path)


def register_external(root, tree_name, *, model_claim=None, sidecar=None):
    """Record an archive and an optional unverified, human-supplied claim."""
    with uproot.open(root) as archive:
        archive[tree_name]
    record = dict(schema='flare-model-provenance-v1', origin='external_declaration',
                  output_sha256=_digest(root), tree_name=tree_name, model_claim=model_claim)
    path = _sidecar(root, sidecar)
    _write(path, record, 'x')
    return str(path)


def verify_sidecar(root, *, run_dir=None, sidecar=None):
    """Check file integrity and model consistency, not authenticity or execution proof."""
    path = _sidecar(root, sidecar)
    if not path.is_file():
        return dict(status='unknown', model_id=None)
    record = json.loads(path.read_text(encoding='utf-8'))
    if record.get('schema') != 'flare-model-provenance-v1':
        raise ValueError('unsupported provenance schema')
    if _digest(root) != record.get('output_sha256'):
        raise ValueError('ROOT output fingerprint mismatch')
    origin = record.get('origin')
    if origin == 'external_declaration':
        return dict(status='declared', model_id=None, model_claim=record.get('model_claim'))
    if origin != 'local_inference':
        raise ValueError('unknown provenance origin')
    model = record['model']
    model_id = _model_id(model)
    if record.get('model_id') != model_id:
        raise ValueError('model fingerprint mismatch')
    if run_dir is None:
        return dict(status='recorded', model_id=None)
    if _model_id(_model(run_dir)) != model_id:
        raise ValueError('run artifacts or configuration mismatch')
    if 'threshold' in record:
        manifest = json.loads((Path(run_dir)/'manifest.json').read_text())
        if record['threshold'] != manifest['working_point']['threshold']:
            raise ValueError('working point threshold mismatch')
    return dict(status='artifact_consistent', model_id=model_id)


def _score_rows(path, tree_name, keys, score):
    with uproot.open(path, array_cache=None) as archive:
        for part in archive[tree_name].iterate([*keys,score], library='np', step_size=50000):
            columns = []
            for name in keys:
                col = part[name]
                if col.ndim != 1 or col.dtype.kind not in 'iuSUO':
                    raise ValueError(f'candidate key {name} must be a scalar integer or string')
                values = col.tolist()
                if col.dtype.kind in 'SO':
                    if not all(isinstance(v,(str,bytes)) for v in values):
                        raise ValueError(f'candidate key {name} must contain scalar strings')
                    values = [v.decode('utf-8') if isinstance(v,bytes) else v for v in values]
                columns.append(values)
            scores = part[score]
            if scores.ndim != 1 or scores.dtype.kind not in 'iuf' or not np.isfinite(scores).all():
                raise ValueError('scores must be finite scalar numbers')
            yield from zip(zip(*columns), map(float,scores))


def _scores(path, tree_name, keys, score):
    result = {}
    for key, value in _score_rows(path, tree_name, keys, score):
        if key in result:
            raise ValueError(f'duplicate candidate key in {path}: {key}')
        result[key] = value
    return result


def _score_summary(left, right, tree, keys, score):
    import sqlite3
    from contextlib import closing
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp, closing(sqlite3.connect(Path(tmp)/'scores.db')) as db:
        for table, path in [('a',left),('b',right)]:
            db.execute(f'CREATE TABLE {table}(k TEXT PRIMARY KEY, s REAL) WITHOUT ROWID')
            rows = ((json.dumps(k),v) for k,v in _score_rows(path,tree,keys,score))
            try:
                db.executemany(f'INSERT INTO {table} VALUES (?,?)',rows)
            except sqlite3.IntegrityError as exc:
                raise ValueError(f'duplicate candidate key in {path}') from exc
        n, mean, maximum = db.execute('SELECT count(*),avg(abs(a.s-b.s)),max(abs(a.s-b.s)) FROM a JOIN b USING(k)').fetchone()
        return dict(matched=n, mean_abs_difference=mean, max_abs_difference=maximum,
                    left_only=db.execute('SELECT count(*) FROM a').fetchone()[0]-n,
                    right_only=db.execute('SELECT count(*) FROM b').fetchone()[0]-n)


def compare_scores(left, right, *, tree_name, key_branches, score_branch='supervised_score',
                   left_run=None, right_run=None, left_sidecar=None, right_sidecar=None, summary_only=False):
    """Compare matched global candidate keys; never pair rows by position."""
    keys = list(key_branches)
    if isinstance(key_branches,str) or not keys or score_branch in keys or len(set(keys)) != len(keys):
        raise ValueError('specify unique global event and candidate key branches')
    lp = verify_sidecar(left, run_dir=left_run, sidecar=left_sidecar)
    rp = verify_sidecar(right, run_dir=right_run, sidecar=right_sidecar)
    relation = ('same' if lp['model_id'] == rp['model_id'] else 'different') if lp['model_id'] and rp['model_id'] else 'unknown'
    report = dict(model_relation=relation, left_provenance=lp, right_provenance=rp, key_branches=keys)
    if summary_only:
        return dict(report, **_score_summary(left,right,tree_name,keys,score_branch))
    a = _scores(left, tree_name, keys, score_branch)
    b = _scores(right, tree_name, keys, score_branch)
    shared = a.keys() & b.keys()
    rows = [dict(key=list(k), left=a[k], right=b[k], difference=b[k]-a[k]) for k in sorted(shared)]
    return dict(report, matched=rows,
                left_only=[list(k) for k in sorted(a.keys()-b.keys())],
                right_only=[list(k) for k in sorted(b.keys()-a.keys())])
