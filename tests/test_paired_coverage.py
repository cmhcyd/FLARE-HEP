import unittest

import numpy as np

from utils import modeling_bias as mb


class CalibrationTests(unittest.TestCase):
    def test_effective_counts(self):
        s = ([0,0], [1,1], [1,1])
        t = mb.control_weights(s,s,edges=[[0,1]])
        self.assertEqual(t['net_neff'], [1])
        with self.assertRaises(mb.InsufficientControl):
            mb.control_weights(s,s,edges=[[0,1]],min_neff=2)

    def test_transfer(self):
        c = mb.calibrated_efficiency(([4,6],[10,10]),([5,2],[10,10]),([4,4],[10,10]))
        self.assertAlmostEqual(c['corrected'], .4)
        with self.assertRaises(mb.InsufficientControl):
            mb.calibrated_efficiency(([2],[2]),([1],[1]),([0],[1]))

    def test_joint(self):
        def measure(m):
            a,b = m['x']
            return {'nominal':(a,1),'other':(b,1)}
        r = mb.paired_bootstrap({'x':[1,2]},measure,reps=100,seed=42)
        v = np.array(r['joint']['covariance'])
        self.assertAlmostEqual(v[0,0]+v[1,1]-2*v[0,1], r['selections']['other']['delta_error']**2)
        self.assertGreaterEqual(np.linalg.eigvalsh(v).min(), -1e-12)
        self.assertEqual(r['joint']['valid'],100)
