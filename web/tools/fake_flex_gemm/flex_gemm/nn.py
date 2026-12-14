import itertools
import math

import torch
from torch import nn

from .ops import NeighborCache

OFFSETS = torch.tensor(list(itertools.product(range(-1, 2), repeat=3)), dtype=torch.long)  # (27, 3)


def _keys(coords: torch.Tensor, sparse_shape) -> torch.Tensor:
    """Linearise (b, i, j, k) coords; -1 for anything out of bounds."""
    c = coords.long()
    _, s1, s2, s3 = (int(s) for s in sparse_shape)
    oob = (c[:, 1:] < 0).any(-1) | (c[:, 1] >= s1) | (c[:, 2] >= s2) | (c[:, 3] >= s3)
    k = ((c[:, 0] * s1 + c[:, 1]) * s2 + c[:, 2]) * s3 + c[:, 3]
    return torch.where(oob, torch.full_like(k, -1), k)


def lookup(table_coords: torch.Tensor, query_coords: torch.Tensor, sparse_shape) -> torch.Tensor:
    """Index of each query coord in table_coords, or -1 if absent."""
    tk = _keys(table_coords, sparse_shape)
    qk = _keys(query_coords, sparse_shape)
    order = torch.argsort(tk)
    sk = tk[order]
    pos = torch.searchsorted(sk, qk).clamp(max=sk.numel() - 1)
    found = (sk[pos] == qk) & (qk >= 0)
    return torch.where(found, order[pos], torch.full_like(pos, -1))


class SubmanifoldConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, algorithm=None, bias=True):
        super().__init__()
        assert kernel_size == 3
        self.weight = nn.Parameter(torch.empty(out_channels, 3, 3, 3, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, feats, coords, shape, neighbor_cache=None):
        sparse_shape = shape[:4]
        c = coords.long()
        w = self.weight.flatten(1, 3)  # (Co, 27, Ci)
        out = feats.new_zeros(feats.shape[0], w.shape[0])
        for v in range(27):
            q = c.clone()
            q[:, 1:] += OFFSETS[v]
            idx = lookup(c, q, sparse_shape)
            ok = idx >= 0
            if ok.any():
                out[ok] += feats[idx[ok]] @ w[:, v, :].t()
        if self.bias is not None:
            out = out + self.bias
        return out, NeighborCache()


class SparsePool3d(nn.Module):
    def __init__(self, kernel_size=2, stride=2, reduce="mean"):
        super().__init__()
        assert kernel_size == stride and reduce == "mean"
        self.factor = int(kernel_size)

    def forward(self, feats, coords, shape, output_shape=None, **_):
        c = coords.long().clone()
        c[:, 1:] = torch.div(c[:, 1:], self.factor, rounding_mode="floor")
        out_coords, inverse = torch.unique(c, dim=0, return_inverse=True)
        summed = feats.new_zeros(out_coords.shape[0], feats.shape[1]).index_add_(0, inverse, feats)
        count = feats.new_zeros(out_coords.shape[0]).index_add_(0, inverse, torch.ones_like(feats[:, 0]))
        return summed / count[:, None], out_coords.to(coords.dtype), output_shape, NeighborCache()


class SparseUpsample3d(nn.Module):
    def __init__(self, scale_factor=2, mode="nearest"):
        super().__init__()
        assert mode == "nearest"
        self.factor = int(scale_factor)

    def forward(self, feats, coords, shape, output_coords=None, output_shape=None, neighbor_cache=None):
        q = output_coords.long().clone()
        q[:, 1:] = torch.div(q[:, 1:], self.factor, rounding_mode="floor")
        idx = lookup(coords, q, shape[:4])
        assert (idx >= 0).all(), "upsample target without a parent"
        return feats[idx], output_coords, output_shape, NeighborCache()
