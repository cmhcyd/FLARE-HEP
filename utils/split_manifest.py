"""Audit frozen input rows using the existing supervised splits.npz schema."""
import json
from pathlib import Path

import numpy as np

from .bias_samples import _key_order
from .identity import file_sha256


def save_split(path, samples, provenance):
    """Persist all rows returned by bias_samples.read_samples, before filtering."""
    roles, files, ids, entries = [], [], [], []
    keys = provenance['event_keys']
    for role, columns in samples.items():
        if _key_order(columns, keys) != provenance['roles'][role]['key_order_sha256']:
            raise ValueError('event key order changed after reading inputs')
    offsets = dict.fromkeys(samples, 0)
    parts = {key: [] for key in keys}
    for i, source in enumerate(provenance['sources']):
        role, n = source['role'], source['entries']
        start = offsets[role]
        for key in keys:
            parts[key].append(samples[role][key][start:start+n])
        offsets[role] += n
        files.append(source['path'])
        roles.append(np.full(n, role))
        ids.append(np.full(n, i))
        entries.append(np.arange(n))
    if any(offsets[k] != len(v['__group__']) for k, v in samples.items()):
        raise ValueError('use original unfiltered inputs')
    if any(np.result_type(*[v.dtype for v in a]).kind not in 'iu' for a in parts.values()):
        raise ValueError('incompatible integer event keys')
    with Path(path).open('xb') as f:
        np.savez_compressed(f, files=files, role=np.concatenate(roles), file_id=np.concatenate(ids),
                            entry=np.concatenate(entries), provenance=json.dumps(provenance),
                            **{'group_'+k: np.concatenate(a) for k, a in parts.items()})


def audit_split(path, columns, *, require_independent=True):
    """Report matching unique keys by role. Default: reject overlap."""
    path = Path(path)
    if path.is_dir():
        manifest = json.loads((path/'manifest.json').read_text())
        path = path/'splits.npz'
        if file_sha256(path) != manifest['split_sha256']:
            raise ValueError('split fingerprint mismatch')
    with np.load(path, allow_pickle=False) as z:
        keys = [k[6:] for k in z.files if k.startswith('group_')]
        if not keys or any(k not in columns for k in keys):
            raise ValueError('original event keys required; cannot establish independence')
        arrays = [np.asarray(columns[k]) for k in keys]
        if any(a.ndim != 1 or not a.size or len(a) != len(arrays[0]) or a.dtype.kind not in 'iu' for a in arrays):
            raise ValueError('expected aligned integer keys')
        target = set(zip(*(a.tolist() for a in arrays)))
        roles = z['role']
        archived = [z['group_'+k] for k in keys]
        if roles.ndim != 1 or not roles.size or roles.dtype.kind != 'U' or any(
                a.shape != roles.shape or a.dtype.kind not in 'iub' for a in archived):
            raise ValueError('expected aligned archived roles and event keys')
        matches = {}
        for i, key in enumerate(zip(*(a.tolist() for a in archived), strict=True)):
            if key in target and roles[i] != 'exclude':
                matches.setdefault(str(roles[i]), set()).add(key)
    counts = {k: len(v) for k, v in matches.items()}
    if require_independent and counts:
        raise ValueError(f'event overlap with archived splits: {counts}')
    return dict(keys=keys, groups=len(target), overlap=counts)
