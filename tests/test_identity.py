import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import uproot

from utils.evaluate import run_evaluation
from utils.supervised import _partition, _read, validate_config


class Identity(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.files = []
        for j in range(2):
            path = self.path / f'{j}.root'
            with uproot.recreate(path) as f:
                f.mktree('T', dict(batch=np.full(8, j), unit=np.arange(8)//2,
                                   kind=np.arange(8)//2%2, assignment=np.arange(8)//4,
                                   x=np.arange(8)+j, fixed=np.zeros(8, dtype=int)))
            self.files.append(str(path))
        self.cfg = dict(data=dict(train=self.files), tree_name='T', features=['x'], target='kind',
                        group_by=['batch','unit'], run_dir=str(self.path/'out'))

    def roles(self, **options):
        cfg = validate_config({**self.cfg, **options})
        cols, pool, initial, identity, inputs = _read(cfg)
        return _partition(cfg, cols, pool, initial, self.path, inputs, identity['file_id'])

    def test_predefined(self):
        policy = dict(method='predefined', branch='assignment')
        roles = self.roles(split=policy)
        self.assertEqual(roles.tolist(), (['train']*4 + ['validation']*4)*2)
        with self.assertRaisesRegex(ValueError, 'restricted'):
            self.roles(split=policy, features=['assignment'])
        with self.assertRaisesRegex(ValueError, 'integer 0'):
            self.roles(split=dict(method='predefined', branch='unit'), group_by=[])
        with self.assertRaisesRegex(ValueError, 'overlap'), self.assertWarns(UserWarning):
            self.roles(split=policy, group_by=['batch'])

    def test_source(self):
        roles = self.roles(split=dict(method='source'))
        self.assertEqual(len(set(roles[:8])), 1)
        self.assertEqual(len(set(roles[8:])), 1)
        self.assertNotEqual(roles[0], roles[8])
        with self.assertRaisesRegex(ValueError, 'overlap'), self.assertWarns(UserWarning):
            self.roles(split=dict(method='source'), group_by=['unit'])

    def test_audit(self):
        cfg = dict(target='kind', tree_name='T', samples={'sample':self.files},
                   group_by=['fixed','unit'], cuts={'pass':'x > 0'}, run_dir=self.cfg['run_dir'])
        with self.assertRaisesRegex(ValueError, '4 groups have inconsistent batch'):
            run_evaluation(dict(cfg, group_invariants=['batch']))
        with self.assertWarnsRegex(UserWarning, 'fixed'):
            result = run_evaluation(cfg)
        report = json.loads((self.path/'out'/'report.json').read_text())['identity']['sample']
        self.assertEqual(report, result['identity']['sample'])
        self.assertEqual((report['rows'], report['groups'], report['cross_file_groups']), (16,4,4))
