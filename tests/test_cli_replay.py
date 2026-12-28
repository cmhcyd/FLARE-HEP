import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import uproot


class CLIReplay(unittest.TestCase):
    def test_seed_and_probability_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = np.arange(40, dtype='f4') / 40
            for folder in ('train', 'infer'):
                (root / folder).mkdir()
                with uproot.recreate(root / folder / 'rows.root') as file:
                    file.mktree('Events', dict(x=x, label=(x > .5).astype('i4')))
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / 'main.py'),
                       '--data_dir', tmp, '--tree_name', 'Events', '--scalar_branches', 'x',
                       '--target_branches', 'label', '--num_classes', '2', '--pos_class', '1',
                       '--model_class', 'model.MLP.MLP', '--model_args', '{"hidden_dim":8}',
                       '--loss_class', 'torch.nn.CrossEntropyLoss', '--device', 'cpu',
                       '--batch_size', '8', '--epochs', '1', '--train_seed', '123']
            def run(*args):
                result = subprocess.run(command + list(args), cwd=tmp, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for i in range(2):
                run('--mode', 'train', '--ckpt', f'{i}.pt')
                run('--mode', 'infer', '--ckpt', f'{i}.pt', '--pred_prob', '--save_pred', f'{i}.npy')
            probs = np.load(root / '0.npy')
            self.assertEqual(probs.shape, (40, 2))
            np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
            np.testing.assert_array_equal(probs, np.load(root / '1.npy'))
            run('--mode', 'infer', '--ckpt', '0.pt', '--save_pred', 'classes.npy')
            np.testing.assert_array_equal(probs.argmax(1), np.load(root / 'classes.npy'))
