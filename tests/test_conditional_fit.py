import json
import unittest

import numpy as np

from utils.modeling_bias import conditional_fit


class ConditionalFit(unittest.TestCase):
    def setUp(self):
        self.cols = dict(__group__=[1, 1, 2, 3, 4], x=[-1, 0, 1, 2, np.nan],
                         y=[0, 0, 0, 0, 0], s=[0,.2,.6,1,0], m=[0,1,1,2,3])
        self.sample = self.cols, np.array([True]*4+[False])
        def fit(edges, n, response):
            return n.sum()/response.sum(), np.ones_like(n)
        self.kw = dict(observable='m', score='s', edges=[0,1,2], score_edges=[0,.5,1],
                       partitions={'split':('x+y',[0,1])}, models={'a':fit,'b':fit}, reps=40, seed=11)

    def test_joint_partition_and_paired_errors(self):
        result = conditional_fit(self.sample, self.sample, **self.kw)
        self.assertEqual(result, conditional_fit(self.sample, self.sample, **self.kw))
        json.dumps(result, allow_nan=False)
        r = result['scans']['split']
        self.assertEqual(r['data_scores'], [[1,0],[1,0],[0,2]])
        self.assertEqual(r['acceptance'], [.2,.2,.4])
        self.assertEqual(r['observed'], [[1,0],[0,1],[0,2]])
        b = r['fits']['b']
        self.assertEqual(b['shared'], 5.)
        self.assertGreater(b['bootstrap']['error'], 0.)
        self.assertAlmostEqual(b['partition_shift']['error'], 0.)
        self.assertEqual(b['model_shift']['error'], 0.)

    def test_failed_model_does_not_discard_other_pairs(self):
        self.kw['models']['failed'] = lambda *a: None
        r = conditional_fit(self.sample, self.sample, **self.kw)['scans']['split']['fits']
        self.assertEqual(r['failed']['model_shift']['valid'], 0)
        self.assertIsNone(r['failed']['shared'])
        self.assertGreater(r['a']['partition_shift']['valid'], 30)

    def test_no_dropped_rows(self):
        for override in [dict(edges=[0,1]), dict(score_edges=[.1,1]),
                         dict(partitions={'bad':('x',[1,1])}), dict(partitions={'bad':('x/y',[1])})]:
            with self.assertRaises(ValueError):
                conditional_fit(self.sample, self.sample, **(self.kw | override))

    def test_joint_likelihood_recovers_known_yield(self):
        from examples.conditional_fit_cpu_demo import likelihood
        response = np.array([[0,.1,.2,.1,0],[0,.1,.1,.1,0]])
        bg = np.array([[4,6,8,10,12],[30,25,20,15,10]])
        yield_, fitted = likelihood(np.arange(6), 100*response+bg, response)
        self.assertAlmostEqual(yield_, 100, delta=.05)
        np.testing.assert_allclose(fitted, bg, atol=.01)
