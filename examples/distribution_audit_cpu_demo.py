"""Synthetic million-row provenance audit and correlation-only domain shift."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import uproot

from flare_hep.utils.distribution_audit import audit_sources, distribution_probe
from flare_hep.utils.evaluation_report import write_report


def run():
    with TemporaryDirectory() as tmp:
        samples = {}
        for i, role in enumerate(('train', 'validation')):
            path = Path(tmp)/(role+'.root')
            with uproot.create(path) as f:
                f.mktree('events', {'event':np.arange(500000)//2+i*250000})
            samples[role] = [path]
        start = perf_counter()
        audit = audit_sources(samples, tree='events', event_keys=['event'])
        elapsed = perf_counter()-start
        assert all(s['rows']==500000 and s['groups']==250000 and not s['review_keys'] for s in audit['roles'].values())
    rng = np.random.default_rng(3686)
    features = [f'x{i}' for i in range(8)]
    def sample(offset):
        a = {k:rng.normal(size=4000) for k in features}
        a['x1'] = .95*a['x0'] + np.sqrt(1-.95**2)*a['x1']
        a['__group__'] = np.arange(4000)+offset
        return a
    data, mc = sample(0), sample(4000)
    null = distribution_probe(data, mc, features=features, seed=3686, locate=True)
    mc['x1'] *= -1
    shift = distribution_probe(data, mc, features=features, seed=3686, locate=True)
    assert shift['pairs'][0]['first']=='x0' and shift['pairs'][0]['second']=='x1'
    assert .45 < null['mean_auc'] < .55 and shift['mean_auc'] > .8
    return dict(roles=audit['roles'], audit_seconds=elapsed, null=null, correlation_shift=shift)


if __name__ == '__main__':
    result = run()
    with Path(sys.argv[1]).open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    if len(sys.argv) > 2:
        directory = Path(sys.argv[2])
        directory.mkdir()
        write_report(directory, dict(rows=[], details=[], working_points={}, distribution={
            'Synthetic control: matched distributions':result['null'],
            'Synthetic stress test: reversed correlation':result['correlation_shift']}))
