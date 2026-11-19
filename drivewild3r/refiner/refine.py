"""The recurrent refinement loop.

Each pass renders the current Gaussians at the context cameras, turns the difference to the input images into a
per-view error feature map, and gathers state and error for every Gaussian by PROJECTION: a Gaussian samples the
maps of the views that actually see it (in frustum and at, or in front of, that view's rendered surface). The
lookup therefore does not depend on how many Gaussians there are or where they came from. A kNN point transformer
then predicts the update.

Schedule (`steps` = K):
    K geometry passes   means / scales / rotations / opacities, from the context views. Each context view is
                        rendered in its OWN lighting, so its error carries geometry and texture, not illumination.
    K colour passes     spherical harmonics only. With reference frames, the Gaussians those frames see take their
                        error from them, rendered in the reference lighting; the rest keep the context error.
Geometry is final before any reference frame is used, so nothing from the references can reach it.
"""
from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F

from ..gaussians import Gaussians, build_covariance
from ..lighting import SceneLight
from ..renderer import render
from .network import RefinerNet

IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


def _imnet(x):
    mean = torch.tensor(IMNET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMNET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def project(means, extrinsics, intrinsics, h, w):
    """[N,3] world -> per-view pixel coords and camera depth.

    Returns uv [V,N,2] in normalised [-1,1] grid_sample convention, z [V,N] and an in-frustum mask [V,N]."""
    w2c = torch.linalg.inv(extrinsics.float())                      # [V,4,4]
    X = torch.einsum("vij,nj->vni", w2c[:, :3, :3], means.float()) + w2c[:, None, :3, 3]
    z = X[..., 2]
    K = intrinsics.float().clone()
    K[:, 0] *= w
    K[:, 1] *= h
    uv = torch.einsum("vij,vnj->vni", K, X / z.clamp_min(1e-6)[..., None])[..., :2]
    inside = (z > 0.1) & (uv[..., 0] >= 0) & (uv[..., 0] <= w - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= h - 1)
    grid = torch.stack([uv[..., 0] / (w - 1) * 2 - 1, uv[..., 1] / (h - 1) * 2 - 1], -1)
    return grid, z, inside


def gather_weights(means, extrinsics, intrinsics, depth, tol=0.05):
    """Per-(view, Gaussian) weights for sampling that view's maps.

    A Gaussian takes its features from the views that actually see it: in frustum and in front of, or at, that
    view's rendered surface. Occluded points would otherwise pick up the error of whatever is drawn in front of
    them. Falls back to the single best view when nothing agrees, so no Gaussian is left without a signal."""
    h, w = depth.shape[-2:]
    grid, z, inside = project(means, extrinsics, intrinsics, h, w)
    d = F.grid_sample(depth[:, None].float(), grid[:, None], mode="bilinear", align_corners=True,
                      padding_mode="border")[:, 0, 0]                                   # [V,N]
    agree = inside & (z <= d * (1 + tol) + 1e-3)
    rel = (z - d).abs() / z.clamp_min(1e-6)
    wgt = agree.float()
    none = wgt.sum(0) == 0
    if none.any():                       # fall back to the least-disagreeing view
        best = torch.where(inside, rel, torch.full_like(rel, 1e9)).argmin(0)
        wgt[best[none], torch.nonzero(none, as_tuple=True)[0]] = 1.0
    wgt = wgt / wgt.sum(0, keepdim=True).clamp_min(1e-6)
    return grid, wgt


def sample_maps(maps, grid, wgt):
    """maps [V,C,H,W] -> [N,C], bilinear at `grid`, view-averaged by `wgt`."""
    maps = maps.float()
    out = torch.zeros(grid.shape[1], maps.shape[1], device=maps.device, dtype=maps.dtype)
    for k in range(maps.shape[0]):                 # only the (view, Gaussian) pairs with weight: most are zero
        idx = wgt[k].nonzero()[:, 0]
        if len(idx):
            s = F.grid_sample(maps[k:k + 1], grid[k:k + 1, None, idx], mode="bilinear", align_corners=True,
                              padding_mode="border")[0, :, 0]                           # [C,n]
            out = out.index_add(0, idx, s.T * wgt[k, idx, None].to(s.dtype))
    return out


class Refiner:
    """Runs `RefinerNet` on a Gaussian cloud of any size."""

    def __init__(self, net: RefinerNet, tol: float = 0.05, amp: bool = True):
        self.net, self.tol, self.amp = net, tol, amp

    def _autocast(self, device):
        return torch.amp.autocast(device_type=device.type, enabled=self.amp, dtype=torch.bfloat16)

    def _features(self, rgb):
        """ResNet features of images [V,3,H,W] on the latent grid."""
        net = self.net
        lh, lw = rgb.shape[-2] // net.latent_down, rgb.shape[-1] // net.latent_down
        with self._autocast(rgb.device):
            fs = net.update_feature(_imnet(rgb))
        out = []
        for f in fs:
            if f.shape[-2:] != (lh, lw):
                f = F.interpolate(f, size=(lh, lw), mode="bilinear", align_corners=True)
            out.append(f)
        return torch.cat(out, 1)

    def _error_maps(self, render_rgb, gt_rgb, feats_gt):
        """Per-view error feature map on the latent grid: feature difference + projected colour difference, then
        attention across the views."""
        net = self.net
        v, _, h, w = render_rgb.shape
        ld = net.latent_down
        lh, lw = h // ld, w // ld
        corr = self._features(render_rgb) - feats_gt                              # [V,C,lh,lw]
        rgb = F.pixel_unshuffle(render_rgb - gt_rgb, ld)                          # [V,3 ld^2,lh,lw]
        rgb = net.update_rgb_error_proj(rgb.permute(0, 2, 3, 1).reshape(1, v * lh * lw, -1))
        err = corr.permute(0, 2, 3, 1).reshape(1, v * lh * lw, -1) + rgb
        with self._autocast(render_rgb.device):
            for blk in net.update_error_attn:
                err = blk(err, v=v, h=lh, w=lw)
        return err.float().reshape(v, lh, lw, -1).permute(0, 3, 1, 2)

    def _render_context(self, g, context, light, hw):
        """Context renders; with a lighting model each view k sees the cloud relit to its own lighting code."""
        if light is None:
            r = render(g, context["extrinsics"], context["intrinsics"], hw)
            return r.color[0], r.depth[0]
        cols, deps = [], []
        sh = g.harmonics[0].float()
        for k in range(context["extrinsics"].shape[1]):
            gk = replace(g, harmonics=light.relight_to_view(sh, k)[None])
            r = render(gk, context["extrinsics"][:, k:k + 1], context["intrinsics"][:, k:k + 1], hw)
            cols.append(r.color[0]); deps.append(r.depth[0])
        return torch.cat(cols), torch.cat(deps)

    @torch.no_grad()
    def __call__(self, context: dict, cond: torch.Tensor, gaussians: Gaussians, steps: int,
                 context_mask: torch.Tensor | None = None, light: SceneLight | None = None,
                 reference: dict | None = None, e_reference: torch.Tensor | None = None,
                 color_steps: int | None = None) -> Gaussians:
        """
        context        {"extrinsics" [1,V,4,4] c2w, "intrinsics" [1,V,3,3] normalised, "image" [1,V,3,H,W] in [0,1]}
        cond           [V,C,H/4,W/4] condition features (FeedbackAdapter)
        context_mask   [V,1,H,W], 1 = static: the error on transient pixels is zeroed
        light          SceneLight of this cloud; None = no lighting model (errors rendered as predicted)
        reference      optional lighting references with cameras: {"extrinsics" [1,R,4,4], "intrinsics" [1,R,3,3],
                       "image" [1,R,3,H,W], "mask" [R,1,H,W] or None}; needs `light` and `e_reference` [d]
        """
        net = self.net
        extr, intr, gt_rgb = context["extrinsics"][0], context["intrinsics"][0], context["image"][0]
        v, _, h, w = gt_rgb.shape
        lh, lw = h // net.latent_down, w // net.latent_down
        with self._autocast(gt_rgb.device):
            state_map = net.update_proj(cond.detach())
        state_map = state_map.float()
        feats_gt = self._features(gt_rgb)

        means = gaussians.means[0].detach()
        scales = gaussians.scales[0].detach()
        rot = gaussians.rotations_unnorm[0].detach()
        opac_raw = torch.logit(gaussians.opacities[0].detach(), eps=1e-6)[:, None]
        shs = gaussians.harmonics[0].detach().flatten(1)                     # [N, 3 d_sh]
        sh_dim = 3 * net.d_sh
        assert shs.shape[1] == sh_dim, f"refiner expects {net.d_sh} SH coefficients per channel"

        light_cond = None
        if reference is not None:
            assert light is not None and e_reference is not None, "reference frames need the lighting model"
            feats_ref = self._features(reference["image"][0])
            if net.has_light_proj:
                light_cond = light.features(gaussians.harmonics[0].float(), e_reference)

        def build():
            rn = rot / (rot.norm(dim=-1, keepdim=True) + 1e-8)
            return Gaussians(means=means[None], covariances=build_covariance(scales, rn)[None],
                             harmonics=shs.reshape(-1, 3, net.d_sh)[None],
                             opacities=torch.sigmoid(opac_raw)[..., 0][None], scales=scales[None],
                             rotations=rn[None], rotations_unnorm=rot[None])

        g, state, nbrs = gaussians, None, None
        schedule = ["geo"] * steps + ["sh"] * (steps if color_steps is None else color_steps)
        for ps in schedule:
            col, dep = self._render_context(g, context, light, (h, w))
            grid, wgt = gather_weights(means, extr, intr, dep, self.tol)
            if state is None:
                state = sample_maps(state_map, grid, wgt)
            err = self._error_maps(col, gt_rgb, feats_gt)
            if context_mask is not None:
                err = err * F.adaptive_avg_pool2d(context_mask.float(), (lh, lw))
            e_pt = sample_maps(err, grid, wgt)
            if ps == "sh" and reference is not None:
                ref = reference
                gr = replace(g, harmonics=light.relight(g.harmonics[0].float(), e_reference)[None])
                rr = render(gr, ref["extrinsics"], ref["intrinsics"], (h, w))
                err_r = self._error_maps(rr.color[0], ref["image"][0], feats_ref)
                if ref.get("mask") is not None:
                    err_r = err_r * F.adaptive_avg_pool2d(ref["mask"].float(), (lh, lw))
                grid_r, z_r, in_r = project(means, ref["extrinsics"][0], ref["intrinsics"][0], h, w)
                d_r = F.grid_sample(rr.depth[0][:, None].float(), grid_r[:, None], mode="bilinear",
                                    align_corners=True, padding_mode="border")[:, 0, 0]
                seen = (in_r & (z_r <= d_r * (1 + self.tol) + 1e-3)).float()       # [R,N] references that see it
                vis = seen.sum(0) > 0
                e_r = sample_maps(err_r, grid_r, seen / seen.sum(0, keepdim=True).clamp_min(1.0))
                e_pt = torch.where(vis[:, None], e_r, e_pt)
            if ps == "sh" and light_cond is not None:
                e_pt = e_pt + net.update_light_proj(light_cond.float())
            gcat = torch.cat((means, scales, rot, opac_raw, shs), -1)
            with self._autocast(means.device):
                st0 = state
                x = net.update_module[0](torch.cat((gcat, st0, e_pt), -1))
                # a colour pass leaves the means alone, so its neighbours stay valid for the next one
                if ps == "sh":
                    if nbrs is None:
                        nbrs = net.update_module[1].neighbours(means)
                else:
                    nbrs = None
                state = net.update_module[1](means, x, nbrs) + st0
                delta = net.update_head(state).float()
            d_m, d_s, d_r, d_o, d_sh = delta.split((3, 3, 4, 1, sh_dim), -1)
            if ps == "geo":
                means = means + d_m
                scales = (scales + d_s).clamp(min=net.clamp_min_scale)
                rot = rot + d_r
                opac_raw = opac_raw + d_o
            else:
                shs = shs + d_sh
            g = build()
        return g
