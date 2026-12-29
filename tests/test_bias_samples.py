import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import uproot

from utils.bias_samples import read_samples, score_window


class BiasSamplesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)

    def root(self, name, ids, **columns):
        path = self.directory / name
        with uproot.recreate(path) as output:
            output.mktree('T', {'event': np.asarray(ids), **columns})
        return path

    def test_groups_and_provenance(self):
        a = self.root('a.root', np.array([2**60, 2**60, 2**60 + 1], dtype=np.int64))
        b = self.root('b.root', np.array([2**60 + 2, 2**60 + 3], dtype=np.int64))
        c = self.root('c.root', np.array([2**60 + 4, 2**60 + 4], dtype=np.int64), score=np.array([.1, .2]))
        samples = {'train': [a], 'validation': [b], 'control': [c]}
        data, provenance = read_samples(samples, tree='T', event_keys=['event'], columns=['score'])
        np.testing.assert_array_equal(data['train']['__group__'], [0, 0, 1])
        np.testing.assert_array_equal(data['validation']['__group__'], [2, 3])
        np.testing.assert_array_equal(data['control']['__group__'], [4, 4])
        self.assertNotIn('score', data['train'])
        self.assertEqual(provenance['roles']['train']['groups'], 2)
        self.assertEqual(provenance['roles']['control']['rows'], 2)
        self.assertEqual(len(provenance['sources'][0]['sha256']), 64)
        json.dumps(provenance)
        self.assertEqual(provenance, read_samples(samples, tree='T', event_keys=['event'], columns=['score'])[1])

    def test_overlap_duplicate_and_invalid_keys(self):
        a = self.root('a.root', [1, 1, 2])
        b = self.root('b.root', [2, 3])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            read_samples({'train': [a], 'infer': [b]}, tree='T', event_keys=['event'], columns=[])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            read_samples({'train': [a, a]}, tree='T', event_keys=['event'], columns=[])
        invalid = self.root('invalid.root', [1., 2.])
        with self.assertRaisesRegex(ValueError, 'scalar integers'):
            read_samples({'train': [invalid]}, tree='T', event_keys=['event'], columns=[])
        with self.assertRaisesRegex(ValueError, 'missing event key'):
            read_samples({'train': [a]}, tree='T', event_keys=['missing'], columns=[])

    def test_score_window(self):
        scores = [0., .2, .5, .8, 1., np.nan]
        with self.assertWarnsRegex(RuntimeWarning,'1 nonfinite'):
            np.testing.assert_array_equal(score_window(scores, .2, .8), [False, True, True, True, False, False])
        with self.assertWarnsRegex(RuntimeWarning,'4 rows'):
            np.testing.assert_array_equal(score_window(scores, .2, .8, region=np.array([0, 1, 0, 1, 1, 1], dtype=bool)),
                                          [False, True, False, True, False, False])
        with self.assertRaisesRegex(ValueError,'1 nonfinite'):
            score_window(scores,.2,.8,nonfinite='raise')
        for mode, expected in [('left',[True,False]),('right',[False,True]),('neither',[False,False])]:
            np.testing.assert_equal(score_window([.2,.8],.2,.8,closed=mode), expected)
        with self.assertRaisesRegex(ValueError, 'boolean mask'):
            score_window(scores, .2, .8, region=[1] * 6)


if __name__ == '__main__':
    unittest.main()
