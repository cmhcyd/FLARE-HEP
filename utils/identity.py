"""Diagnostics for declared keys; never infer event identity from row contents."""
import hashlib
import warnings
import numpy as np


def file_sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def audit_groups(cfg, cols, sources):
    names = cfg['group_by']
    labels = cols[cfg['target']]
    report = dict(rows=len(labels), group_by=names)
    if not names or not len(labels):
        return report
    keys = [cols[k] for k in names]
    order = np.lexsort(keys)
    same = np.ones(len(order)-1, dtype=bool)
    constants = []
    for name, key in zip(names, keys):
        values = key[order]
        equal = values[1:] == values[:-1]
        if equal.all():
            constants.append(name)
        same &= equal
    starts = np.r_[0, np.flatnonzero(~same)+1]

    def conflicts(values):
        sorted_values = values[order]
        return int(np.count_nonzero(np.minimum.reduceat(sorted_values, starts) !=
                                    np.maximum.reduceat(sorted_values, starts)))

    report.update(groups=len(starts), constant_fields=constants,
                  mixed_target_groups=conflicts(labels), cross_file_groups=conflicts(sources))
    for name in cfg['group_invariants']:
        count = conflicts(cols[name])
        if count:
            raise ValueError(f'{count} groups have inconsistent {name}; check group_by')
    if constants or report['mixed_target_groups'] or report['cross_file_groups']:
        warnings.warn(f'Check group_by before interpreting groups as events: {report}', stacklevel=2)
    return report
