import tempfile
import unittest
from pathlib import Path

import numpy as np
import uproot

from examples.physics_closure import run
from utils.modeling_bias import audit_split, read_samples, save_split


class ClosureAudit(unittest.TestCase):
    def test_order_and_key_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'source.root'
            with uproot.create(path) as f:
                f.mktree('T', {'event':np.array([4,5])})
            data, meta = read_samples({'train':[path]}, tree='T', event_keys=['event'], columns=[])
            data['train']['event'] = data['train']['event'][::-1]
            with self.assertRaisesRegex(ValueError, 'order'):
                save_split(path.with_suffix('.npz'), data, meta)

    def test_truncated_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'bad.npz'
            np.savez(path, group_evt=[1], role=['train','validation'])
            with self.assertRaisesRegex(ValueError, 'aligned'):
                audit_split(path, {'evt':[2]})

    def test_stress_directions(self):
        result = run(40, 3686)['results']
        self.assertGreater(result['correlation']['x']['bias'], 60)
        self.assertLess(abs(result['correlation']['xy']['bias']), 35)
        self.assertGreater(result['misspecified']['zero_injection']['bias'], 150)
        self.assertLess(abs(result['specified']['zero_injection']['bias']), 25)
