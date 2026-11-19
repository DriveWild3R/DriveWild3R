"""Feed-forward initialisation: Wild3R backbone (VGGT aggregator + camera / depth heads) with low-rank adapters,
calibrated depth lifting, and the compact Gaussian head.

    images + calibrated cameras
        -> aggregator tokens                                   (LoRA-adapted, frozen)
        -> depth per pixel, lifted with the GIVEN cameras      (`Backbone.encode`)
        -> Gaussian attributes for the sampled pixels only     (`Backbone.gaussians`)

The model reconstructs in its own frame at its own scale. `encode` therefore estimates the model-to-metric scale
from the predicted camera positions, re-anchors the given poses to camera 0, divides their translations by that
scale and unprojects the predicted depth through them. `Backbone.gaussians` carries the result back to the metric
world frame of the input cameras.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gaussians import build_covariance
from .third_party.vggt.heads.camera_head import CameraHead
from .third_party.vggt.heads.dpt_head import DPTHead
from .third_party.vggt.heads.gs_head import VGGT_DPT_GS_Head
from .third_party.vggt.models.aggregator import Aggregator
from .third_party.vggt.utils.geometry import batchify_unproject_depth_map_to_point_map
from .third_party.vggt.utils.pose_enc import pose_encoding_to_extri_intri

LAYERS = [4, 11, 17, 23]          # aggregator layers the DPT heads read
SH_DEGREE = 4                     # of the backbone's Gaussian head (25 coefficients per channel)


# ------------------------------------------------------------------------------------------------ LoRA
class LoRA(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.B(self.A(x)) * self.scale


def add_lora(aggregator: nn.Module, r: int, alpha: float) -> int:
    """Wrap the attention qkv / proj and the MLP output layer of every frame and global block."""
    n = 0
    for blocks in (aggregator.frame_blocks, aggregator.global_blocks):
        for blk in blocks:
            blk.attn.qkv = LoRA(blk.attn.qkv, r, alpha)
            blk.attn.proj = LoRA(blk.attn.proj, r, alpha)
            blk.mlp.fc2 = LoRA(blk.mlp.fc2, r, alpha)
            n += 3
    return n


# ------------------------------------------------------------------------------- compact Gaussian head
class DensityMerger(nn.Module):
    """The head's image branch (7x7 conv on the raw image) with two extra input channels: the keep-probability
    map and the realised local anchor density. They tell the per-pixel head how sparse its neighbourhood is, so it
    can emit larger Gaussians where few pixels were sampled."""

    def __init__(self, inner: nn.Sequential, extra: int = 2):
        super().__init__()
        self.inner = inner
        self.extra = extra
        self.density = None               # [V,extra,H,W], set before each forward

    def forward(self, x):
        d = self.density
        if d is None:
            d = x.new_zeros(x.shape[0], self.extra, *x.shape[2:])
        return self.inner(torch.cat([x, d.to(x.dtype)], 1))


def widen_input_merger(head: VGGT_DPT_GS_Head, extra: int = 2) -> None:
    old = head.input_merger[0]
    new = nn.Conv2d(3 + extra, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :3] = old.weight
        if old.bias is not None:
            new.bias.copy_(old.bias)
    head.input_merger[0] = new
    head.input_merger = DensityMerger(head.input_merger, extra)


class GaussianAdapter(nn.Module):
    """Raw head output -> Gaussian parameters (Wild3R / AnySplat's pose-free adapter)."""

    def __init__(self, sh_degree: int = SH_DEGREE):
        super().__init__()
        self.sh_degree = sh_degree
        self.register_buffer("sh_mask", torch.ones((self.d_sh,), dtype=torch.float32), persistent=False)
        for degree in range(1, sh_degree + 1):
            self.sh_mask[degree ** 2:(degree + 1) ** 2] = 0.1 * 0.25 ** degree

    @property
    def d_sh(self) -> int:
        return (self.sh_degree + 1) ** 2

    @property
    def d_in(self) -> int:
        return 7 + 3 * self.d_sh

    def forward(self, raw, eps: float = 1e-8):
        """raw [N, d_in] -> scales [N,3], xyzw rotations [N,4], covariances [N,3,3], harmonics [N,3,d_sh]."""
        scales, rotations, sh = raw.split((3, 4, 3 * self.d_sh), dim=-1)
        scales = (0.001 * F.softplus(scales)).clamp_max(0.3)
        rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)
        sh = sh.reshape(*sh.shape[:-1], 3, self.d_sh) * self.sh_mask
        return scales.float(), rotations.float(), build_covariance(scales, rotations).float(), sh.float()


# ------------------------------------------------------------------------------------------- the model
@dataclass
class Encoded:
    """Output of the frozen part of the model for one set of context views."""
    tokens: List[torch.Tensor]        # 4 x [1,V,P,2048] aggregator layers
    patch_start: int                  # index of the first patch token
    points: torch.Tensor              # [1,V,H,W,3] lifted depth, in the model frame (camera 0, model units)
    image: torch.Tensor               # [1,V,3,H,W] in [0,1]
    scale: float                      # metres per model unit
    c2w0: np.ndarray                  # [4,4] pose of context camera 0 in the metric world

    @property
    def shape(self):
        _, V, _, H, W = self.image.shape
        return V, H, W

    def patch_tokens(self):
        return [t[:, :, self.patch_start:].float() for t in self.tokens]


def robust_scale(pred_c2w: np.ndarray, gt_c2w: np.ndarray) -> float:
    """Model units -> metres, from WITHIN-direction camera distances.

    On mixed-direction context the model registers each driving direction internally but can place the two
    clusters at different scales, so pairs that cross the clusters are excluded."""
    V = len(gt_c2w)
    fwd = gt_c2w[:, :3, 2]
    cluster = (fwd @ fwd[0] > 0).astype(int)
    ratios = []
    for i in range(V):
        for j in range(i + 1, V):
            if cluster[i] != cluster[j]:
                continue
            dp = np.linalg.norm(pred_c2w[i, :3, 3] - pred_c2w[j, :3, 3])
            if dp > 1e-8:
                ratios.append(np.linalg.norm(gt_c2w[i, :3, 3] - gt_c2w[j, :3, 3]) / dp)
    if not ratios:
        raise ValueError("cannot estimate the scene scale: need at least two context cameras that look in the same "
                         "direction and are not at the same position")
    s = float(np.median(ratios))
    if not s > 0:
        raise ValueError("cannot estimate the scene scale: the context cameras share one position (the poses must "
                         "be metric and the cameras must have moved)")
    return s


class Backbone(nn.Module):
    """Wild3R encoder parts used at inference. Attribute names match the Wild3R checkpoint (`encoder.*`)."""

    def __init__(self):
        super().__init__()
        self.aggregator = Aggregator(img_size=518, patch_size=14, embed_dim=1024).to(torch.bfloat16)
        self.camera_head = CameraHead(dim_in=2048)
        self.depth_head = DPTHead(dim_in=2048, output_dim=2, activation="exp", conf_activation="expp1")
        self.gaussian_adapter = GaussianAdapter(SH_DEGREE)
        self.raw_gs_dim = 1 + self.gaussian_adapter.d_in            # opacity + scale, rotation, SH
        self.gaussian_param_head = VGGT_DPT_GS_Head(
            dim_in=2048, patch_size=(14, 14), output_dim=self.raw_gs_dim + 1, activation="norm_exp",
            conf_activation="expp1", features=256)
        widen_input_merger(self.gaussian_param_head)
        self._head_feat = []
        self.gaussian_param_head.scratch.output_conv2[1].register_forward_hook(
            lambda m, i, o: self._head_feat.append(o))

    # ------------------------------------------------------------------ forward
    def _amp(self, device):
        return torch.amp.autocast(device.type, enabled=True, dtype=torch.bfloat16)

    @torch.no_grad()
    def aggregate(self, image: torch.Tensor):
        """image [1,V,3,H,W] in [0,1] -> (list of 4 token tensors [1,V,P,2048], patch start index)."""
        with self._amp(image.device):
            tokens, psi = self.aggregator(image.to(torch.bfloat16), intermediate_layer_idx=LAYERS)
        return [t.float() for t in tokens], psi

    @torch.no_grad()
    def encode(self, image: torch.Tensor, c2w: np.ndarray, K: np.ndarray) -> Encoded:
        """image [1,V,3,H,W] in [0,1]; c2w [V,4,4] metric camera-to-world (OpenCV); K [V,3,3] in pixels of `image`."""
        if image.shape[1] < 2:
            raise ValueError("need at least two context views")
        dev = image.device
        c2w = np.asarray(c2w, np.float64)
        K = np.asarray(K, np.float64)
        tokens, psi = self.aggregate(image)
        with torch.amp.autocast(dev.type, enabled=False):
            pose_enc = self.camera_head(tokens)[-1]
            extr_pred, _ = pose_encoding_to_extri_intri(pose_enc, image.shape[-2:])
            depth_map, _ = self.depth_head(tokens, images=image, patch_start_idx=psi)

            b, v = extr_pred.shape[:2]
            pad = torch.tensor([0, 0, 0, 1.0], device=dev, dtype=extr_pred.dtype).view(1, 1, 1, 4).repeat(b, v, 1, 1)
            pred_c2w = torch.cat([extr_pred, pad], 2).inverse()[0].float().cpu().numpy()
            s = robust_scale(pred_c2w, c2w)

            c2w_inj = np.einsum("ij,njk->nik", np.linalg.inv(c2w[0]), c2w)
            c2w_inj[:, :3, 3] /= s
            w2c = torch.from_numpy(np.linalg.inv(c2w_inj)[:, :3, :]).float()[None].to(dev)
            Kt = torch.from_numpy(K).float()[None].to(dev)
            points = batchify_unproject_depth_map_to_point_map(depth_map, w2c, Kt)
        return Encoded(tokens=tokens, patch_start=psi, points=points, image=image, scale=s, c2w0=c2w[0])

    @torch.no_grad()
    def gaussians(self, enc: Encoded, density: torch.Tensor, pixel: torch.Tensor):
        """Gaussians of the sampled pixels, in the METRIC WORLD frame of the input cameras.

        density [1,V,2,H,W] (sampler.density_channels); pixel [N] flat (view, y, x) indices of the kept pixels.
        Returns (means [N,3], covariances [N,3,3], opacities [N], harmonics [N,3,25], head features [V,128,H/4,W/4]).
        The harmonics stay in the frame of context camera 0.
        """
        V, H, W = enc.shape
        dev = enc.image.device
        head = self.gaussian_param_head
        head.input_merger.density = density.to(dev).flatten(0, 1)
        self._head_feat.clear()
        try:
            out = head(enc.tokens, None, enc.image, patch_start_idx=enc.patch_start, image_size=(H, W),
                       frames_chunk_size=max(8, V))       # one chunk: the density channels are not sliced
        finally:
            head.input_merger.density = None
        head_feat = F.avg_pool2d(torch.cat(self._head_feat, 0).float(), 4)
        self._head_feat.clear()

        feats = out[0, :, :self.raw_gs_dim].permute(0, 2, 3, 1).reshape(-1, self.raw_gs_dim)[pixel]
        pts = enc.points.reshape(-1, 3)[pixel]
        del out
        opac = feats[:, 0].sigmoid().float()
        _, _, cov, sh = self.gaussian_adapter(feats[:, 1:])

        s = enc.scale                                    # model frame -> metric world: x_w = s R0 x + t0
        G0 = torch.from_numpy(enc.c2w0).to(dev)
        R0, t0 = G0[:3, :3], G0[:3, 3]
        means = (s * (pts.double() @ R0.T) + t0).float()
        cov = ((s ** 2) * (R0 @ cov.double() @ R0.T)).float()
        return means, cov, opac, sh, head_feat
