import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import uproot

from utils.evaluate import run_evaluation


class Composition(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)/'out'
        path = self.out.parent/'records.root'
        with uproot.recreate(path) as f:
            f.mktree('Events', dict(group=np.array([1,1,2,3,4,5,6]),
                label=np.array([0,0,0,0,0,1,0]), x=np.array([0,0,0,1,2,1,3]),
                code=np.array([2**63+1,2**63+1,7,7,8,9,10],dtype='u8'),
                keep=np.array([0,1,0,1,0,1,1]), w=np.array([2,2,1,1,2,1,1])))
        self.cfg = dict(samples={'held':[str(path)]}, target='label', cuts={'accept':'keep > 0'},
                        group_by=['group'], run_dir=str(self.out), weights={'nominal':'w','signed':'w-1.5'},
                        observables={'axis':dict(column='x',bins=[0,1,2])},
                        composition=dict(category='code',observable='axis'))

    def test_weighted_closure(self):
        parts = run_evaluation(self.cfg)['composition']
        nominal = [p for p in parts if not p['signed']]
        self.assertEqual(len(nominal),4)
        self.assertEqual(max(p['category'] for p in nominal),2**63+1)
        self.assertEqual(sum(p['count_before'] for p in nominal),5)
        self.assertAlmostEqual(sum(p['contribution_pp'] for p in nominal if p['low']==0),100*((2/5)/(3/8)-1))
        self.assertTrue(all(p['retention'] is None and p['contribution_pp'] is None for p in parts if p['signed']))
        with (self.out/'composition.csv').open() as f:
            self.assertEqual(len(list(csv.DictReader(f))),len(parts))

    def test_events(self):
        parts = run_evaluation(dict(self.cfg,evaluation_unit='event'))['composition']
        self.assertEqual(sum(p['count_before'] for p in parts if not p['signed']),4)
        self.assertEqual(sum(p['count_after'] for p in parts if not p['signed']),2)

    def test_conflicting_event_codes(self):
        self.cfg['composition']['category']='keep'
        with self.assertRaisesRegex(ValueError,'inconsistent'):
            run_evaluation(dict(self.cfg,evaluation_unit='event'))
