import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from utils import modeling_bias as mb


class ModelingBias(unittest.TestCase):
    def test_contamination_and_cluster_variance(self):
        data = ([0, 0, 1], [2, 3, 4], [0, 0, 1])
        mc = ([0, 0, 1], [1, 1, 2], [1, 2, 3])
        t = mb.control_weights(data, mc, edges=[[0, 1, 2]], contamination=([0], [1], [4]))
        np.testing.assert_allclose(t['ratio'], [2, 2])
        np.testing.assert_allclose(t['error'], np.sqrt([34, 32])/2)
        np.testing.assert_allclose(t['mc_neff'], [2, 1])

    def test_two_axes_and_support(self):
        x = [[0, 0], [0, 1], [1, 0], [2, 2]]
        mc = (x, np.ones(4), np.arange(4))
        t = mb.control_weights((x, [1, 2, 3, 4], np.arange(4)), mc, edges=[[0, 1, 2]]*2)
        np.testing.assert_equal(mb.apply_weights(t, x[::-1]), [4, 3, 2, 1])
        with self.assertRaises(ValueError):
            mb.apply_weights(t, [[-1, 1]])
        for bad in ([[0, 0, 2]], [[0, 1, 2, 3]]):
            with self.assertRaises(ValueError):
                mb.control_weights(([0], [1], [1]), ([0], [1], [2]), edges=bad)
        with self.assertRaises(mb.InsufficientControl):
            mb.control_weights(mc, mc, contamination=(x, [1, 2, 3, 4], np.arange(4)), edges=[[0, 1, 2]]*2)

    def test_paired_corrected_yields(self):
        def measure(m):
            a, b, c = m['data']
            self.assertEqual(a, b)
            self.assertEqual(a+c, 2)
            eff = (a+1)/4
            return {'alt': (a+3*eff, eff), 'nominal': (a, eff)}
        result = mb.paired_bootstrap({'data': [7, 7, 8]}, measure, reps=50, seed=13)
        row = result['selections']['alt']
        self.assertGreater(row['error'], 0)
        self.assertAlmostEqual(row['delta'], 3.)
        self.assertAlmostEqual(row['delta_error'], 0.)

    def test_failed_replicas(self):
        def measure(m):
            if m['x'][0] != 1:
                return None
            return dict(nominal=(1, 1), alt=(0, 1))
        v = mb.paired_bootstrap({'x': [1, 2]}, measure, reps=50, seed=12)
        self.assertTrue(0 < v['valid'] < 50)
        self.assertAlmostEqual(v['failure_rate'], 1-v['valid']/50)

    def test_demo(self):
        from examples.modeling_bias_cpu_demo import run
        with tempfile.TemporaryDirectory() as d:
            results = [run(Path(d)/name, reps=20, toys=30) for name in ('a', 'b')]
            for r in results:
                self.assertEqual(r.pop('provenance')['roles']['data']['groups'], 3400)
                self.assertEqual(r['yields']['valid'], 20)
                self.assertEqual(r['fit_yields']['valid'], 20)
                self.assertAlmostEqual(r['sculpting']['selections']['before']['shape_tv'], 0.)
                self.assertGreater(r['sculpting']['selections']['narrow']['shape_tv'], .01)
                self.assertIsNotNone(r['diagnostics']['weighted']['probe']['auc'])
                self.assertTrue(r['diagnostics']['nominal']['composition'])
                self.assertTrue(abs(r['yields']['selections']['weighted']['corrected']-400)<100)
                json.dumps(r, allow_nan=False)
            self.assertEqual(*results)
            path = Path(d)/'a'/'splits.npz'
            with self.assertRaisesRegex(ValueError, 'overlap'):
                mb.audit_split(path, {'event': [2, 2]})
            self.assertEqual(mb.audit_split(path, {'event': [-1]})['overlap'], {})

    def test_archived_training_split(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            np.savez(p/'splits.npz', group_run=[1,1,2,2], group_evt=[2,2,2,3],
                     role=['train','train','validation','test'])
            digest = hashlib.sha256((p/'splits.npz').read_bytes()).hexdigest()
            (p/'manifest.json').write_text(json.dumps({'split_sha256':digest}))
            overlap = mb.audit_split(p, {'run':[1,2], 'evt':[2,3]}, require_independent=False)
            self.assertEqual(overlap['overlap'], {'train':1,'test':1})
            (p/'splits.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                mb.audit_split(p, {'run':[2], 'evt':[2]})

    def test_sculpting(self):
        args = ([0, 1, 2, 3], [.1,.2,.3,.9], {'cut':[True,False,True,True]})
        r = mb.sculpting(*args, edges=[0,1,2,3,4], score_edges=[0,.5,1], fit=lambda e,n: None)
        self.assertFalse(r['selections']['cut']['fit_ok'])
        np.testing.assert_allclose(r['selections']['cut']['delta_curvature'], [2/3,-1/3])
        np.testing.assert_allclose(r['selections']['cut']['score_fraction'], [2/3,1/3])
