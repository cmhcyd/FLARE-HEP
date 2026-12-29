import json
import unittest

import numpy as np

from utils.modeling_bias import mc_templates


class TemplateTests(unittest.TestCase):
    def test_grouped_migration_and_shared_variations(self):
        ids = [10,10,20,30]
        w = [1,2,4,-1]
        views = {'nominal':([0,.5,1,2],[True]*4,w),
                 'shift':([0,1,2,3],[True,True,True,False],w)}
        report = mc_templates(ids, views, edges=[0,1,2])
        self.assertEqual(report['sumw'], [[3,3],[1,6]])
        events = np.array([[3,0,1,2],[0,4,0,4],[0,-1,0,0]])
        np.testing.assert_equal(report['covariance'], events.T @ events)
        np.testing.assert_allclose(np.array(report['error']).ravel()**2, (events**2).sum(0))
        json.dumps(report, allow_nan=False)

    def test_empty_and_out_of_range(self):
        r = mc_templates([7], {'empty':([np.nan],[False],[1])}, edges=[0,1])
        self.assertEqual(r['covariance'], [[0]])
        with self.assertRaises(ValueError):
            mc_templates([7], {'bad':([2],[True],[1])}, edges=[0,1])
