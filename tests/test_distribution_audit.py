import tempfile
import unittest
from pathlib import Path

import numpy as np
import uproot

from utils.distribution_audit import audit_sources, distribution_probe


class AuditTests(unittest.TestCase):
    def test_cross_chunk_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            def source(name, keys):
                path = Path(tmp)/name
                with uproot.create(path) as f:
                    f.mktree('T',{'event':np.asarray(keys,dtype='u8')})
                return [path]
            a = source('a.root',[2**63,2**63,3])
            b = source('b.root',[2**63+1,4])
            args = dict(tree='T',event_keys=['event'],step_size=1)
            r = audit_sources({'a':a,'b':b},**args)
            self.assertEqual(r['roles']['a']['groups'],2)
            self.assertEqual(r['roles']['a']['constant_fields'],[])
            self.assertAlmostEqual(r['roles']['a']['repeated_fraction'],1/3)
            c = source('constant.root',[99]*20)
            stats = audit_sources({'a':a,'c':c},**args)['roles']['c']
            self.assertTrue(stats['review_keys'])
            self.assertEqual(stats['constant_fields'],['event'])
            with self.assertRaisesRegex(ValueError,'overlap'):
                audit_sources({'a':a,'b':b+source('c.root',[3])},**args)

    def test_group_probe(self):
        a = dict(__group__=np.repeat(np.arange(20),2),x=np.zeros(40))
        with self.assertRaisesRegex(ValueError,'overlap'):
            distribution_probe(a,a,features=['x'],seed=1)
        b = dict(__group__=np.arange(40)+100,x=np.ones(40))
        report = distribution_probe(a,b,features=['x'],seed=1)
        self.assertEqual(report['fold_auc'],[1.,1.,1.])
