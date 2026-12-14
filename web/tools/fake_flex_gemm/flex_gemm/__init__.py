"""Pure-PyTorch stand-in for FlexGEMM (CPU reference only).

Implements exactly the three primitives MoGe-3's refiner uses, with FlexGEMM's
semantics (see FlexGEMM @ b2fadb2):
  * SubmanifoldConv3d: out[n] = b + sum_v W[:, v, :] @ x[idx(coord[n] + delta_v)],
    delta_v = itertools.product(range(-1, 2), repeat=3) (last dim fastest),
    weight layout (Co, 3, 3, 3, Ci).
  * SparsePool3d(k=s=2, mean): output coords = unique(floor(coord / 2)),
    feature = mean of the children that exist.
  * SparseUpsample3d(nearest, output_coords given): out[n] = x[idx(floor(coord[n] / 2))].
Slow but simple; used to produce ground truth for the browser port.
"""
from . import nn, ops  # noqa: F401
