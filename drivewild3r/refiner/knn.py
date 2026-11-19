"""k-nearest neighbours of a point cloud with itself, for the refiner's point transformer.

With the `pointops` CUDA extension (third_party/pointops) the search is exact and fast: below 150k points the
brute-force kernel, above that the same kernel restricted to the Morton leaves that can hold a neighbour. Without
it a chunked pure-PyTorch search is used: same neighbours up to ties, but much slower.
"""
from __future__ import annotations

import warnings

import torch

try:
    import pointops
    HAVE_POINTOPS = True
except ImportError:                                   # pragma: no cover - depends on the installation
    pointops = None
    HAVE_POINTOPS = False

MIN_POINTS = 150_000        # below this the pruning costs what it saves
_warned = False


def _part1by2(x):
    x = x & 0x1fffff
    x = (x | x << 32) & 0x1f00000000ffff
    x = (x | x << 16) & 0x1f0000ff0000ff
    x = (x | x << 8) & 0x100f00f00f00f00f
    x = (x | x << 4) & 0x10c30c30c30c30c3
    return (x | x << 2) & 0x1249249249249249


@torch.no_grad()
def _knn_pointops(k: int, p: torch.Tensor, leaf: int = 512) -> torch.Tensor:
    """Exact kNN through the pointops kernel, pruned by Morton leaves.

    Points are Morton-sorted and cut into equal leaves. A first search inside each leaf and its two Morton
    neighbours bounds the k-th distance of every query in the leaf. A leaf whose box is farther than that bound
    cannot hold a true neighbour, so each leaf then searches only the leaves that survive."""
    n = p.shape[0]
    full = torch.tensor([n], device=p.device)
    if n < MIN_POINTS:
        return pointops.knn_query(k, p, full, p, full)[0]
    lo, hi = p.min(0).values, p.max(0).values
    q = ((p - lo) / (hi - lo).max().clamp_min(1e-12) * 2097151).long()
    order = (_part1by2(q[:, 0]) | _part1by2(q[:, 1]) << 1 | _part1by2(q[:, 2]) << 2).argsort()
    s = p[order]
    L = n // leaf                                                       # leaves; the last one takes the remainder
    start = torch.arange(L + 1, device=p.device) * leaf
    start[-1] = n
    size = start[1:] - start[:-1]
    lid = torch.arange(L, device=p.device).repeat_interleave(size)

    def search(pairs_q, pairs_c):
        """Leaf pairs_q[i] scans leaf pairs_c[i]; pairs_q is sorted and holds every leaf."""
        cnt = size[pairs_c]
        where = torch.arange(cnt.max(), device=p.device)[None].repeat(len(pairs_c), 1)
        cand = (start[pairs_c][:, None] + where)[where < cnt[:, None]]  # sorted-cloud indices, leaf by leaf
        per_q = torch.zeros(L, dtype=torch.long, device=p.device).index_add_(0, pairs_q, cnt)
        return cand, pointops.knn_query(k, s[cand], per_q.cumsum(0).int(), s, start[1:].int())

    # upper bound from each leaf and the two leaves next to it in Morton order (wrapped)
    q0 = torch.arange(L, device=p.device).repeat_interleave(3)
    c0 = (q0 + torch.tensor([-1, 0, 1], device=p.device).repeat(L) + L) % L
    _, (_, d0) = search(q0, c0)
    r2 = torch.zeros(L, device=p.device).scatter_reduce_(0, lid, d0[:, -1].square(), "amax", include_self=True)

    # keep the leaves whose box lies within the bound; slightly inflated so rounding cannot prune a true neighbour
    li = lid[:, None].expand(-1, 3)
    bmin = torch.full((L, 3), torch.inf, device=p.device).scatter_reduce_(0, li, s, "amin")
    bmax = torch.full((L, 3), -torch.inf, device=p.device).scatter_reduce_(0, li, s, "amax")
    gap = (bmin[None] - bmax[:, None]).clamp_min(0) + (bmin[:, None] - bmax[None]).clamp_min(0)
    qi, ci = (gap.square().sum(-1) <= r2[:, None] * (1 + 1e-5)).nonzero(as_tuple=True)
    cand, (idx, _) = search(qi, ci)
    out = torch.empty_like(idx)
    out[order] = order[cand[idx]].int()
    return out


@torch.no_grad()
def _knn_torch(k: int, p: torch.Tensor, pairs_per_chunk: float = 2e8) -> torch.Tensor:
    """Brute force in chunks of queries. O(N^2): fine for tests and small clouds, slow for 100k+ Gaussians."""
    n = p.shape[0]
    p = p.float()
    sq = (p * p).sum(-1)
    chunk = max(1, int(pairs_per_chunk // max(n, 1)))
    out = torch.empty(n, k, dtype=torch.long, device=p.device)
    for i in range(0, n, chunk):
        q = p[i:i + chunk]
        d = sq[i:i + chunk, None] + sq[None] - 2.0 * (q @ p.T)
        out[i:i + chunk] = d.topk(k, dim=1, largest=False).indices
    return out


def knn(k: int, p: torch.Tensor) -> torch.Tensor:
    """p [N,3] -> indices [N,k] (int64) of each point's k nearest points, itself included, nearest first."""
    global _warned
    p = p.float().contiguous()
    if p.shape[0] < k:
        raise ValueError(f"need at least {k} Gaussians for the refiner, got {p.shape[0]}")
    if HAVE_POINTOPS and p.is_cuda:
        return _knn_pointops(k, p).long()
    if not _warned and p.shape[0] > 20_000:
        warnings.warn("pointops is not installed: falling back to a slow pure-PyTorch neighbour search "
                      "(see README, 'Installation')", stacklevel=2)
        _warned = True
    return _knn_torch(k, p)
