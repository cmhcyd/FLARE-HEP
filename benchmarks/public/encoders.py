"""Standalone tree PLE examples for finite, training-imputed inputs."""
import heapq
import math

import numpy as np
import torch
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from torch.nn import functional as F

MAX_FEATURE_LEAVES = 128


def _matrix(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError('X must be a nonempty finite 2D matrix')
    return x


def _tree(x, y, leaves, seed):
    tree = DecisionTreeClassifier(max_leaf_nodes=leaves,
                                  min_samples_leaf=max(2, int(len(y) * .005)),
                                  random_state=seed)
    tree.fit(x.reshape(-1, 1), y)
    return tree


def _gain(t, node):
    left, right = t.children_left[node], t.children_right[node]
    return (t.weighted_n_node_samples[node] * t.impurity[node]
            - t.weighted_n_node_samples[left] * t.impurity[left]
            - t.weighted_n_node_samples[right] * t.impurity[right]) / t.weighted_n_node_samples[0]


def _knots(col, splits):
    return np.unique(np.asarray(np.r_[col.min(), splits, col.max()], dtype=np.float32))



def fit_adaptive(x, y, budget, seed=0):
    x = _matrix(x)
    y = np.asarray(y)
    n, d = x.shape
    if budget < d:
        raise ValueError('budget is smaller than number of input features')
    if budget == d:
        return dict(n_features=d, features=range(d), knots=[_knots(col, []) for col in x.T], width=d)
    trees, heap = [], []
    splits = [[] for _ in range(d)]
    for j in range(d):
        model = _tree(x[:, j], y, min(MAX_FEATURE_LEAVES, budget - d + 1), seed + j)
        tree = model.tree_
        trees.append(tree)

    def push(j, node):
        t = trees[j]
        if node < 0 or t.children_left[node] < 0:
            return
        score = _gain(t, node)
        if score > 0:
            heapq.heappush(heap, (-score, j, node))

    for j in range(d):
        push(j, 0)
    while heap and sum(map(len, splits)) < budget - d:
        _, j, node = heapq.heappop(heap)
        t = trees[j]
        splits[j].append(t.threshold[node])
        push(j, t.children_left[node])
        push(j, t.children_right[node])
    knots = [_knots(x[:, j], splits[j]) for j in range(d)]
    return dict(n_features=d, features=range(d), knots=knots,
                width=sum(max(1, len(k)-1) for k in knots))


def transform(X, state, batch_size=65536):
    """Apply frozen knots in batches; output is always float32."""
    x = _matrix(X)
    if x.shape[1] != state['n_features'] or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('feature count mismatch or invalid batch size')
    out = np.empty((len(x), state['width']), dtype=np.float32)
    for start in range(0, len(x), batch_size):
        batch = x[start:start + batch_size]
        pos = 0
        for j, knots in zip(state['features'], state['knots']):
            width = max(1, len(knots) - 1)
            if len(knots) == 1:
                out[start:start + len(batch), pos] = 0
            else:
                out[start:start + len(batch), pos:pos + width] = np.clip(
                    (batch[:, j, None] - knots[:-1]) / np.diff(knots), 0, 1)
            pos += width
    return out


class LearnableTreePLE(nn.Module):
    def __init__(self, state, plr=False):
        super().__init__()
        if str(state['mode']) != 'tree_ple' or bool(state['append_valid_mask']):
            raise ValueError('Expected tree_ple without appended mask')
        mean = np.asarray(state['mean'], dtype=np.float64).reshape(-1)
        std = np.asarray(state['std'], dtype=np.float64).reshape(-1)
        self.register_buffer('mean', torch.from_numpy(mean))
        self.register_buffer('std', torch.from_numpy(std))
        self.anchors = nn.ParameterList()
        self.increments = nn.ParameterList()
        self.widths = []
        nodes, offsets = state['nodes'], state['offsets']
        for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
            knots = (np.asarray(nodes[start:end], dtype=np.float64) - mean[i]) / std[i]
            self.widths.append(max(len(knots) - 1, 1))
            if len(knots) > 1:
                delta = torch.from_numpy(np.diff(knots))
                self.anchors.append(nn.Parameter(torch.tensor(knots[0], dtype=torch.float64)))
                self.increments.append(nn.Parameter(delta + torch.log(-torch.expm1(-delta))))
            else:
                self.register_buffer(f'knots_{i}', torch.from_numpy(knots.copy()))
        self.output_width = sum(self.widths)
        self.set_epoch(1)
        self.plr = plr
        if plr:
            channels = 8
            self.frequency = nn.Parameter(torch.randn(len(mean), channels) * 0.01)
            self.projection = nn.Parameter(torch.empty(len(mean), channels * 2, channels))
            self.bias = nn.Parameter(torch.zeros(len(mean), channels))
            nn.init.uniform_(self.projection, -1 / math.sqrt(channels * 2), 1 / math.sqrt(channels * 2))
            self.output_width += len(mean) * channels

    def boundaries(self, i):
        if not hasattr(self, f'knots_{i}'):
            j = sum(not hasattr(self, f'knots_{k}') for k in range(i))
            anchor = self.anchors[j].reshape(1)
            return torch.cat((anchor, anchor + F.softplus(self.increments[j]).cumsum(0)))
        return getattr(self, f'knots_{i}')

    def boundary_parameters(self):
        return list(self.anchors) + list(self.increments)

    def set_epoch(self, epoch):
        for parameter in self.boundary_parameters():
            parameter.requires_grad_(epoch > 3)

    def forward(self, x):
        z = (x.to(torch.float64) - self.mean) / self.std
        ple = []
        for i in range(z.shape[1]):
            knots = self.boundaries(i)
            if len(knots) == 1:
                ple.append(z[:, i:i + 1] * 0)
            else:
                ple.append(((z[:, i:i + 1] - knots[:-1]) / (knots[1:] - knots[:-1])).clamp(0, 1))
        if self.plr:
            periodic = z.to(self.frequency.dtype).unsqueeze(-1) * self.frequency * (2 * math.pi)
            periodic = torch.cat((periodic.cos(), periodic.sin()), dim=-1)
            plr = torch.relu(torch.einsum('bfd,fdo->bfo', periodic, self.projection) + self.bias)
            ple.append(plr.flatten(1))
        return torch.cat(ple, dim=1).float()


if __name__ == '__main__':
    from flare_hep.utils.numeric import fit_encoding, apply_encoding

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
