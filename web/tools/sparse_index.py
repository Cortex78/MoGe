"""Index tables for MoGe-3's sparse refiner, in numpy.

This is the specification that buildTables() in web/app/moge3.js reproduces exactly. Given
the (u, v, log z) map of shape (H0, W0) it builds, for each of the 5 levels:
  nbr[l]   (27, M_l)  int32  neighbour voxel index per 3x3x3 tap, M_l = missing
                              (taps in itertools.product(-1..1, repeat=3) order over (i, j, z))
  pool[l]  (8, M_l+1) int32  children of each level l+1 voxel, M_l = padding
  poolw[l] (M_l+1, 1) f32    1 / number of children
  up[l]    (M_l,)     int32  parent (level l+1) of each level l voxel
  encidx   (M_4,)     int32  i4 * W4 + j4, pixel of the encoder feature map
Level 0 has one voxel per pixel in row-major order. Coarser levels are the
unique floor(coord / 2) of the level below, ordered by key (i * W + j) * Z + z.
"""
import itertools

import numpy as np

OFFSETS = np.array(list(itertools.product(range(-1, 2), repeat=3)), dtype=np.int64)  # (27, 3)


def quantize_logz(logz: np.ndarray, resolution: float = 256.0) -> np.ndarray:
    """torch.round(logz * resolution) in fp32, minus its minimum (round half to even)."""
    zq = np.round((logz.astype(np.float32) * np.float32(resolution)).astype(np.float32)).astype(np.int64)
    return zq - zq.min()


def neighbours(ci, cj, cz, H, W):
    """(27, M) neighbour table for voxels sorted by key (ci * W + cj) * Z + cz."""
    M = ci.shape[0]
    Z = int(cz.max()) + 2
    key = (ci * W + cj) * Z + cz
    assert np.all(np.diff(key) > 0), "voxels must be sorted by key and unique"
    nbr = np.full((27, M), M, dtype=np.int32)
    for v, (di, dj, dz) in enumerate(OFFSETS):
        ni, nj, nz = ci + di, cj + dj, cz + dz
        ok = (ni >= 0) & (ni < H) & (nj >= 0) & (nj < W) & (nz >= 0)
        q = (ni * W + nj) * Z + nz
        pos = np.searchsorted(key, q)
        pos = np.minimum(pos, M - 1)
        hit = ok & (key[pos] == q)
        nbr[v, hit] = pos[hit]
    return nbr


def level0_neighbours(zq: np.ndarray):
    """Level 0 is a height field (one voxel per pixel): direct lookup."""
    H, W = zq.shape
    M = H * W
    nbr = np.full((27, H, W), M, dtype=np.int32)
    idx = np.arange(M, dtype=np.int32).reshape(H, W)
    for v, (di, dj, dz) in enumerate(OFFSETS):
        # target pixel (i + di, j + dj) for every (i, j)
        i0, i1 = max(0, -di), H - max(0, di)
        j0, j1 = max(0, -dj), W - max(0, dj)
        src = zq[i0:i1, j0:j1]
        dst = zq[i0 + di:i1 + di, j0 + dj:j1 + dj]
        hit = dst == src + dz
        block = nbr[v, i0:i1, j0:j1]
        block[hit] = idx[i0 + di:i1 + di, j0 + dj:j1 + dj][hit]
    return nbr.reshape(27, M)


def downsample(ci, cj, cz, H, W):
    """Parent voxels (sorted by key), child->parent map, children table."""
    M = ci.shape[0]
    pi, pj, pz = ci >> 1, cj >> 1, cz >> 1
    H2, W2 = (H + 1) // 2, (W + 1) // 2
    Z2 = int(pz.max()) + 2
    key = (pi * W2 + pj) * Z2 + pz
    ukey, parent = np.unique(key, return_inverse=True)
    parent = parent.astype(np.int64).reshape(-1)
    P = ukey.shape[0]
    qi = ukey // Z2 // W2
    qj = (ukey // Z2) % W2
    qz = ukey % Z2
    # children table: slot = rank of the child among its siblings (in child order)
    order = np.argsort(parent, kind="stable")
    counts = np.bincount(parent, minlength=P)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    slot = np.empty(M, dtype=np.int64)
    slot[order] = np.arange(M) - starts[parent[order]]
    assert counts.max() <= 8
    children = np.full((8, P), M, dtype=np.int32)
    children[slot, parent] = np.arange(M, dtype=np.int32)
    poolw = (1.0 / counts).astype(np.float32)[:, None]
    return (qi, qj, qz, H2, W2), parent.astype(np.int32), children, poolw


def build_tables(logz: np.ndarray, levels: int = 5, resolution: float = 256.0):
    zq = quantize_logz(logz, resolution)
    H, W = zq.shape
    ci, cj = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    ci, cj, cz = ci.reshape(-1), cj.reshape(-1), zq.reshape(-1)
    t = {"nbr0": level0_neighbours(zq)}
    for l in range(levels - 1):
        (ci, cj, cz, H, W), parent, children, poolw = downsample(ci, cj, cz, H, W)
        t[f"up{l}"] = parent
        t[f"pool{l}"] = children
        t[f"poolw{l}"] = poolw
        t[f"nbr{l + 1}"] = neighbours(ci, cj, cz, H, W)
    t["encidx"] = (ci * W + cj).astype(np.int32)
    return t
