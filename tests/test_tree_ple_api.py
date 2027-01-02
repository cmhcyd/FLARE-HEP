import unittest

import numpy as np
import torch

from flare_hep.ple import LearnableTreePLE, fit_adaptive, transform
from flare_hep.utils.numeric import apply_encoding, fit_encoding


class TreePLETest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(9).normal(size=(300, 4)).astype('float32')
        self.x[:, 1] = 1
        self.y = (self.x[:, 0] + self.x[:, 2] > 0).astype(int)

    def test_budget_and_batches(self):
        for budget in (4, 12):
            state = fit_adaptive(self.x, self.y, budget)
            z = transform(self.x, state)
            self.assertEqual(z.shape, (300, budget))
            np.testing.assert_array_equal(z, transform(self.x, state, batch_size=17))
            self.assertTrue(((z >= 0) & (z <= 1)).all())
        with self.assertRaises(ValueError):
            fit_adaptive(self.x, self.y, 3)

    def test_training_and_reload(self):
        mask = np.isfinite(self.x)
        state = fit_encoding(self.x, mask, self.y, dict(mode='tree_ple', bins=8))
        fixed = apply_encoding(self.x, mask, state)
        x = torch.from_numpy(self.x)
        for plr in (False, True):
            enc = LearnableTreePLE(state, plr)
            self.assertEqual(enc.output_width, fixed.shape[1] + 32 * plr)
            np.testing.assert_allclose(enc(x).detach().numpy()[:, :fixed.shape[1]], fixed, atol=1e-5)
            enc.set_epoch(3)
            self.assertFalse(any(p.requires_grad for p in enc.boundary_parameters()))
            opt = torch.optim.AdamW(enc.parameters(), lr=1e-3)
            enc.set_epoch(4)
            enc(x).sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in enc.parameters()))
            opt.step()
            for i in range(x.shape[1]):
                self.assertTrue((enc.boundaries(i).diff() > 0).all())
            restored = LearnableTreePLE(state, plr)
            restored.load_state_dict(enc.state_dict())
            torch.testing.assert_close(enc(x), restored(x))
