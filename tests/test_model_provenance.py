import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import uproot

from utils.model_provenance import (compare_scores, register_external,
                                    verify_sidecar, write_inference_sidecar)


class ModelProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def root(self, name, events, candidates, scores):
        path = self.dir / name
        with uproot.recreate(path) as root:
            root['events'] = dict(event=np.array(events, dtype='i8'),
                                  candidate=np.array(candidates, dtype='i8'),
                                  supervised_score=np.array(scores, dtype='f8'))
        return path

    def make_run(self, name, weights=b'model'):
        run = self.dir / name
        run.mkdir()
        (run / 'model.pt').write_bytes(weights)
        (run / 'scaler.npz').write_bytes(b'scaler')
        digest = lambda name: hashlib.sha256((run / name).read_bytes()).hexdigest()
        manifest = dict(config=dict(features=['a', 'b']),
                        preprocessing=dict(sha256=digest('scaler.npz')),
                        members=[dict(model='model.pt', sha256=digest('model.pt'))],
                        environment=dict(python='3.11'))
        (run / 'manifest.json').write_text(json.dumps(manifest))
        return run

    def test_align_models_and_tampering(self):
        a = self.root('a.root', [1, 1, 2], [0, 1, 0], [0.1, 0.2, 0.3])
        b = self.root('b.root', [2, 1, 3], [0, 0, 0], [0.8, 0.4, 0.9])
        r1, r2 = self.make_run('r1'), self.make_run('r2', b'other')
        write_inference_sidecar(a, r1)
        write_inference_sidecar(b, r1)
        args = dict(tree_name='events', key_branches=['event', 'candidate'])
        report = compare_scores(a, b, left_run=r1, right_run=r1, **args)
        self.assertEqual(report['model_relation'], 'same')
        self.assertEqual([row['key'] for row in report['matched']], [[1, 0], [2, 0]])
        self.assertAlmostEqual(report['matched'][0]['difference'], 0.3)
        self.assertEqual(report['left_only'], [[1, 1]])
        self.assertEqual(report['right_only'], [[3, 0]])
        write_inference_sidecar(b, r2)
        self.assertEqual(compare_scores(a, b, left_run=r1, right_run=r2, **args)['model_relation'], 'different')
        (r1 / 'model.pt').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            verify_sidecar(a, run_dir=r1)
        a.write_bytes(b'tampered')
        with self.assertRaises(ValueError):
            verify_sidecar(a)

    def test_declaration_unknown_and_duplicate(self):
        a = self.root('a.root', [1, 1], [0, 0], [0.1, 0.2])
        b = self.root('b.root', [1], [0], [0.3])
        register_external(a, 'events', model_claim='frozen model')
        self.assertEqual(verify_sidecar(a)['status'], 'declared')
        self.assertEqual(verify_sidecar(b)['status'], 'unknown')
        with self.assertRaises(FileExistsError):
            register_external(a, 'events')
        with self.assertRaisesRegex(ValueError, 'duplicate candidate key'):
            compare_scores(a, b, tree_name='events', key_branches=['event', 'candidate'])

    def test_ttree_text_identity_and_summary(self):
        def write(name, keys, scores):
            path = self.dir / name
            with uproot.create(path) as f:
                f.mktree('T',dict(key=keys,score=np.array(scores)))
            return path
        a = write('a.root',['007','7','other'],[.25,.5,.8])
        b = write('b.root',['7','007'],[.25,.25])
        args = dict(tree_name='T',key_branches=['key'],score_branch='score')
        full = compare_scores(a,b,**args)
        self.assertEqual([row['difference'] for row in full['matched']], [0,-.25])
        summary = compare_scores(a,b,summary_only=True,**args)
        self.assertEqual((summary['matched'],summary['left_only'],summary['right_only']),(2,1,0))
        self.assertEqual(summary['mean_abs_difference'],.125)
        duplicate = write('dup.root',['7','7'],[.2,.3])
        for mode in (True, False):
            with self.assertRaisesRegex(ValueError, 'duplicate candidate'):
                compare_scores(a,duplicate,summary_only=mode,**args)

    def test_inference_writes_sidecar(self):
        from utils.supervised import infer_supervised
        run = self.make_run('run')
        manifest_path = run / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['config'].update(features=['event'], derived=[], tree_name='events', pos_class=1)
        manifest['working_point'] = dict(threshold=0.5)
        manifest_path.write_text(json.dumps(manifest))
        source = self.dir / 'input.root'
        with uproot.recreate(source) as root:
            root['events'] = dict(event=np.array([1, 2]))
        output = self.dir / 'output.root'
        with patch('utils.supervised.predict_supervised', return_value=np.array([[0.8, 0.2], [0.1, 0.9]])):
            infer_supervised(run, [source], output)
        record = json.loads(Path(str(output) + '.provenance.json').read_text())
        self.assertEqual(record['inputs'][0]['sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertIn('torch', record['inference_environment'])
        self.assertEqual(verify_sidecar(output, run_dir=run)['status'], 'artifact_consistent')


if __name__ == '__main__':
    unittest.main()
