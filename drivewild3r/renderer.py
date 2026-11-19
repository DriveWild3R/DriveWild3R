"""Gaussian rasterisation through gsplat, with the compositing the models were trained with."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .gaussians import Gaussians

NEAR, FAR = 0.1, 500.0          # metres
ALPHA_NORM = 0.5


@dataclass
class Render:
    color: torch.Tensor          # [1,V,3,H,W] in [0,1] (not clamped)
    depth: torch.Tensor          # [1,V,H,W] expected depth
    alpha: torch.Tensor          # [1,V,H,W] accumulated opacity


def _rasterization(**kw):
    from gsplat.rendering import rasterization
    return rasterization(**kw)


def render(g: Gaussians, extrinsics: torch.Tensor, intrinsics: torch.Tensor, image_shape: tuple[int, int],
           near: float = NEAR, far: float = FAR, alpha_norm: float = ALPHA_NORM) -> Render:
    """extrinsics [1,V,4,4] camera-to-world (OpenCV), intrinsics [1,V,3,3] normalised by image width / height.

    The background is white. Pixels that are mostly covered are un-premultiplied (they show their Gaussians' own
    colour instead of a blend with the background); a soft ramp of +-0.25 around `alpha_norm` joins the two rules.
    `alpha_norm = 0` blends everything over white.
    """
    height, width = image_shape
    colors = g.harmonics.permute(0, 1, 3, 2)                          # [1,G,d_sh,3]
    sh_degree = int(math.sqrt(colors.shape[-2])) - 1
    Ks = intrinsics.clone()
    Ks[:, :, 0] *= width
    Ks[:, :, 1] *= height
    rc, ra, _ = _rasterization(
        means=g.means, quats=g.rotations_unnorm, scales=g.scales, opacities=g.opacities, colors=colors,
        sh_degree=sh_degree, viewmats=extrinsics.inverse(), Ks=Ks, width=width, height=height,
        near_plane=near, far_plane=far, eps2d=0.3, rasterize_mode="classic", packed=True, absgrad=False,
        sparse_grad=False, render_mode="RGB+ED", covars=g.covariances)
    rgb = rc[..., :3]
    if alpha_norm > 0:
        wt = ((ra - (alpha_norm - 0.25)) / 0.5).clamp(0, 1)
        rgb = wt * rgb / ra.clamp_min(1e-4) + (1 - wt) * (rgb + (1.0 - ra))
    else:
        rgb = rgb + (1.0 - ra)
    return Render(color=rgb.permute(0, 1, 4, 2, 3), depth=rc[..., -1], alpha=ra.squeeze(-1))


@torch.no_grad()
def render_views(g: Gaussians, extrinsics: torch.Tensor, intrinsics: torch.Tensor, image_shape: tuple[int, int],
                 chunk: int = 2, **kw) -> Render:
    """`render` a few views at a time. extrinsics [V,4,4], intrinsics [V,3,3] -> color [V,3,H,W], depth, alpha [V,H,W]."""
    cols, deps, als = [], [], []
    for i in range(0, extrinsics.shape[0], chunk):
        r = render(g, extrinsics[None, i:i + chunk], intrinsics[None, i:i + chunk], image_shape, **kw)
        cols.append(r.color[0]); deps.append(r.depth[0]); als.append(r.alpha[0])
    return Render(torch.cat(cols), torch.cat(deps), torch.cat(als))
