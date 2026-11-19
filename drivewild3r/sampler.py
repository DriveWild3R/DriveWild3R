"""Entropy-based pixel sampling: which context pixels become Gaussians.

Follows SparseSplat (Sec. 3.2):

    E(u,v)   = -sum_i p_i log2 p_i          local Shannon entropy over an NxN grayscale window   (Eq. 1)
    P_tau    = clip(tau * E / log2(L), 0, 1),  L = 256 gray levels                                (Eq. 2)
    keep    <=> r < P_tau(u,v),  r ~ U(0,1), one independent draw per pixel

tau is solved so that the expected number of kept pixels equals the requested Gaussian budget. The map is
multiplied by class weights before that (sky and transient pixels get less of the budget), and the compact
Gaussian head is told the outcome through two extra input channels (`density_channels`).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

L_GRAY = 256      # gray levels, the L of Eq. 2
WINDOW = 7        # the NxN window of Eq. 1


def _gray(img_u8: torch.Tensor) -> torch.Tensor:
    """uint8 RGB [...,3] -> int gray, OpenCV's fixed-point RGB2GRAY."""
    x = img_u8.int()
    return (x[..., 0] * 4899 + x[..., 1] * 9617 + x[..., 2] * 1868 + 8192) >> 14


@torch.no_grad()
def entropy_map(images_u8: np.ndarray, device, window: int = WINDOW, rows: int = 64) -> np.ndarray:
    """Local Shannon entropy in bits. images_u8: uint8 RGB [V,H,W,3] -> float32 [V,H,W].

    Same numbers as skimage.filters.rank.entropy on the gray image: windows shrink at the border (pixels outside
    the image are padded with a sentinel bin and dropped).
    """
    imgs = torch.as_tensor(np.asarray(images_u8), device=device)
    n = window * window
    lut = torch.arange(n + 1, device=device, dtype=torch.float64)
    lut = lut * lut.clamp_min(1).log2()                                   # c log2 c
    out = torch.empty(imgs.shape[:3], device=device, dtype=torch.float64)
    pad = window // 2
    for v, im in enumerate(imgs):
        g = _gray(im)
        g = F.pad(g[None], (pad, pad, pad, pad), value=256)[0]
        win = g.unfold(0, window, 1).unfold(1, window, 1).flatten(-2)     # [H,W,n]
        for y in range(0, win.shape[0], rows):
            w = win[y:y + rows].reshape(-1, n).long()
            c = torch.zeros(len(w), 257, device=device, dtype=torch.int32)
            c.scatter_add_(1, w, torch.ones_like(w, dtype=torch.int32))
            c = c[:, :256]
            pop = c.sum(1, dtype=torch.int64)
            e = pop.double().log2() - lut[c.long()].sum(1) / pop
            # a flat window is exactly 0 (not ~1e-15): Eq. 2 relies on P = 0 there
            out[v, y:y + rows] = e.masked_fill(c.max(1).values.long() == pop, 0).reshape(-1, im.shape[1])
    return out.cpu().numpy().astype(np.float32)


def sampling_map(images_u8: np.ndarray, device, sky: np.ndarray | None = None, transient: np.ndarray | None = None,
                 sky_weight: float = 1.0, transient_weight: float = 1.0) -> np.ndarray:
    """[V,H,W] entropy weighted by class: the keep probability is proportional to it. `sky` / `transient` are bool
    [V,H,W] masks."""
    m = entropy_map(images_u8, device)
    w = np.ones(m.shape, np.float32)
    if sky is not None and sky_weight != 1.0:
        w[sky] = sky_weight
    if transient is not None and transient_weight != 1.0:
        w[transient] = transient_weight
    return (m * w).astype(np.float32)


def keep_prob(ent: np.ndarray, tau: float, L: int = L_GRAY) -> np.ndarray:
    """P_tau = clip(tau * E / log2 L, 0, 1)  (Eq. 2)."""
    return np.clip(tau * ent / np.log2(L), 0.0, 1.0)


@torch.no_grad()
def _fit_tau_sort(ent: np.ndarray, budget: int, L: int, device):
    """Exact root of sum(min(1, tau * E / log2 L)) = budget: sort E; with the i largest pixels saturated the
    equation is linear in tau. None if no root exists."""
    s = torch.as_tensor(np.asarray(ent), device=device).flatten().double().sort(descending=True).values / np.log2(L)
    tail = s.flip(0).cumsum(0).flip(0)
    i = torch.arange(len(s), device=s.device, dtype=torch.float64)
    tau = (budget - i) / tail.clamp_min(1e-30)
    ok = (tau * s <= 1) & torch.cat([s.new_ones(1, dtype=torch.bool), tau[1:] * s[:-1] >= 1])
    return float(tau[ok.nonzero()[0, 0]]) if ok.any() else None


def fit_tau(ent: np.ndarray, budget: int, device="cpu", L: int = L_GRAY, lo: float = 0.0, hi: float = 1e4,
            iters: int = 60) -> float:
    """tau for which the EXPECTED number of sampled pixels equals `budget`."""
    t = _fit_tau_sort(ent, budget, L, device)
    if t is not None:
        return t
    for _ in range(iters):                       # sum(P_tau) is monotone in tau
        mid = 0.5 * (lo + hi)
        if keep_prob(ent, mid, L).sum() > budget:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def sample(ent: np.ndarray, budget: int, seed: int = 0, device="cpu"):
    """Draw the kept pixels. Returns (keep bool [V,H,W], P float32 [V,H,W], tau). `budget >= ent.size` keeps every
    pixel."""
    if budget >= ent.size:
        return np.ones(ent.shape, bool), np.ones(ent.shape, np.float32), float("inf")
    if not float(ent.sum()) > 0:
        raise ValueError("the sampling map is zero everywhere (flat images, or every pixel masked out)")
    tau = fit_tau(ent, budget, device)
    P = keep_prob(ent, tau)
    keep = np.random.default_rng(seed).random(ent.shape) < P
    return keep, P.astype(np.float32), tau


def density_channels(keep: np.ndarray, P: np.ndarray, radius: int = 8) -> torch.Tensor:
    """[1,V,2,H,W]: the keep-probability map and the realised local anchor density (mean of `keep` in a
    (2 radius + 1)^2 window). These are the two extra input channels of the compact Gaussian head."""
    V, H, W = keep.shape
    k = torch.as_tensor(keep, dtype=torch.float32).reshape(1, V, 1, H, W)
    p = torch.as_tensor(P, dtype=torch.float32).reshape(1, V, 1, H, W)
    n = 2 * radius + 1
    loc = F.avg_pool2d(k.flatten(0, 1), n, 1, radius, count_include_pad=False)
    return torch.cat([p, loc.reshape(1, V, 1, H, W)], 2)
