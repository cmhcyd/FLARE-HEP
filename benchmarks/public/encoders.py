"""Synthetic example for FLARE >= 1.2.0."""
import numpy as np
import torch
from flare_hep.ple import LearnableTreePLE, fit_adaptive, transform
from flare_hep.utils.numeric import apply_encoding, fit_encoding


if __name__ == '__main__':
    x = np.random.default_rng(0).normal(size=(500, 4)).astype('float32')
    x[:, 1] = 1
    y = (x[:, 0] + x[:, 2] > 0).astype(int)
    adaptive = fit_adaptive(x, y, 12)
    assert transform(x, adaptive).shape == (500, 12)
    mask = np.isfinite(x)
    state = fit_encoding(x, mask, y, dict(mode='tree_ple', bins=8))
    fixed = apply_encoding(x, mask, state)
    for plr in (False, True):
        enc = LearnableTreePLE(state, plr)
        assert not any(p.requires_grad for p in enc.boundary_parameters())
        enc.set_epoch(4)
        out = enc(torch.from_numpy(x))
        assert out.shape == (len(x), fixed.shape[1] + (8*x.shape[1] if plr else 0))
        np.testing.assert_allclose(out.detach().numpy()[:, :fixed.shape[1]], fixed, atol=1e-5)
        out.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in enc.parameters())
    print('Synthetic PLE checks passed')
