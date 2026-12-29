"""Read independent samples with explicit, globally unique event identities."""
import hashlib
import warnings
import json
from pathlib import Path

import numpy as np
import uproot


from .identity import file_sha256


def _key_order(columns, keys):
    h = hashlib.sha256()
    for key in keys:
        a = np.ascontiguousarray(columns[key])
        h.update(a.dtype.str.encode())
        h.update(a)
    return h.hexdigest()


def read_samples(samples, *, tree, event_keys, columns):
    """Return role columns and provenance; train/validation may contain keys only."""
    if not samples or isinstance(event_keys, str):
        raise ValueError('provide sample roles and a list of event keys')
    keys = list(event_keys)
    if not keys or any(not isinstance(k, str) or not k for k in keys) or len(set(keys)) != len(keys):
        raise ValueError('event_keys must contain distinct nonempty branch names')
    requested = {role: list(columns.get(role, [])) for role in samples} if isinstance(columns, dict) else {role: list(columns) for role in samples}
    if any(not isinstance(k, str) or not k or k == '__group__' for names in requested.values() for k in names) or '__group__' in keys:
        raise ValueError('invalid or reserved column name')
    result, sources, roles, assigned, seen_files, seen_hashes = {}, [], {}, {}, set(), set()
    for role, paths in samples.items():
        if not paths or isinstance(paths, str):
            raise ValueError(f'provide a nonempty file list for {role}')
        names = list(dict.fromkeys(keys + requested[role]))
        parts = {name: [] for name in names}
        groups, role_keys = [], set()
        availability = None
        for name in paths:
            path = Path(name).resolve(strict=True)
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino)
            digest = file_sha256(path)
            if identity in seen_files or digest in seen_hashes:
                raise ValueError(f'duplicate input file: {path}')
            seen_files.add(identity)
            seen_hashes.add(digest)
            with uproot.open(path) as root:
                data = root[tree]
                missing = set(keys) - set(data.keys())
                if missing:
                    raise ValueError(f'missing event key branches in {path}: {sorted(missing)}')
                present = set(names) & set(data.keys())
                missing = set(names) - present
                if missing and role not in ('train', 'validation'):
                    raise ValueError(f'missing columns in {path}: {sorted(missing)}')
                if availability is not None and present != availability:
                    raise ValueError(f'inconsistent columns in role {role}')
                availability = present
                for column in names:
                    if column not in present:
                        continue
                    values = data[column].array(library='np')
                    if values.ndim != 1 or values.dtype.kind not in ('iu' if column in keys else 'iufb'):
                        raise ValueError(f'branch {column} must be scalar ' + ('integers' if column in keys else 'numeric'))
                    parts[column].append(values)
                for key in zip(*(parts[k][-1].tolist() for k in keys)):
                    if key in assigned and assigned[key][0] != role:
                        raise ValueError(f'event overlap between roles {assigned[key][0]} and {role}: {key}')
                    if key not in assigned:
                        assigned[key] = (role, len(assigned))
                    groups.append(assigned[key][1])
                    role_keys.add(key)
                sources.append(dict(role=role, path=str(path), sha256=digest, tree=tree, entries=int(data.num_entries)))
            if path.stat().st_ctime_ns != stat.st_ctime_ns:
                raise ValueError(f'input changed while reading: {path}')
        if not groups:
            raise ValueError(f'empty role: {role}')
        output = {}
        for name, chunks in parts.items():
            if chunks:
                if name in keys and np.result_type(*(chunk.dtype for chunk in chunks)).kind not in 'iu':
                    raise ValueError(f'incompatible integer types for {name}')
                output[name] = np.concatenate(chunks)
        output['__group__'] = np.asarray(groups, dtype=np.int64)
        result[role] = output
        payload = json.dumps(sorted(role_keys), separators=(',', ':')).encode()
        constants = [k for k in keys if output[k].min() == output[k].max()]
        roles[role] = dict(**key_diagnostics(len(groups),len(role_keys),constants), group_sha256=hashlib.sha256(payload).hexdigest(),
                           key_order_sha256=_key_order(output, keys))
    return result, dict(event_keys=keys, tree=tree, sources=sources, roles=roles)


def key_diagnostics(rows, groups, constants):
    return dict(rows=rows, groups=groups, constant_fields=constants,
                repeated_fraction=(rows-groups)/rows, rows_per_group=rows/groups,
                review_keys=bool(constants or rows >= 10*groups))


def score_window(scores, low, high, *, region=None, closed='both', nonfinite='warn'):
    """Select finite scores; report invalid values within the requested region."""
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite([low, high]).all() or low > high:
        raise ValueError('scores must be one-dimensional and low must not exceed high')
    if closed not in ('left','right','both','neither') or nonfinite not in ('warn','raise'):
        raise ValueError('invalid closed or nonfinite policy')
    mask = np.ones(len(scores), dtype=bool)
    if region is not None:
        region = np.asarray(region)
        if region.shape != scores.shape or region.dtype != np.bool_:
            raise ValueError('region must be a boolean mask matching scores')
        mask &= region
    invalid = int(np.count_nonzero(mask & ~np.isfinite(scores)))
    if invalid:
        message = f'{invalid} nonfinite scores in region of {mask.sum()} rows'
        if nonfinite == 'raise':
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    mask &= scores >= low if closed in ('both','left') else scores > low
    mask &= scores <= high if closed in ('both','right') else scores < high
    return mask
