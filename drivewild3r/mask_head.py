"""Transient-mask head: a DPT head on the backbone's aggregator tokens that predicts, per context pixel, whether
it belongs to a transient object (vehicles, pedestrians, ...).

Four intermediate aggregator layers -> per-layer 1x1 projection -> multi-scale resize -> RefineNet-style fusion ->
2-conv output head. The forward returns raw logits; apply a sigmoid and threshold for a mask.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Positional embedding of the head. Kept local on purpose: the head was trained with exactly this UV grid
# (spans normalised by 1 + aspect), which is not the grid the VGGT depth head uses.

def _make_sincos_pos_embed(embed_dim: int, pos: torch.Tensor, omega_0: float = 100) -> torch.Tensor:
    omega = torch.arange(embed_dim // 2, dtype=torch.double, device=pos.device)
    omega /= embed_dim / 2.0
    omega = 1.0 / omega_0**omega
    pos = pos.reshape(-1)
    out = torch.einsum("m,d->md", pos, omega)
    emb = torch.cat([torch.sin(out), torch.cos(out)], dim=1)
    return emb.float()


def position_grid_to_embed(pos_grid: torch.Tensor, embed_dim: int, omega_0: float = 100) -> torch.Tensor:
    H, W, grid_dim = pos_grid.shape
    assert grid_dim == 2
    pos_flat = pos_grid.reshape(-1, grid_dim)
    emb_x = _make_sincos_pos_embed(embed_dim // 2, pos_flat[:, 0], omega_0=omega_0)
    emb_y = _make_sincos_pos_embed(embed_dim // 2, pos_flat[:, 1], omega_0=omega_0)
    emb = torch.cat([emb_x, emb_y], dim=-1)
    return emb.view(H, W, embed_dim)


def create_uv_grid(width: int, height: int, aspect_ratio: float | None = None,
                   dtype: torch.dtype | None = None, device: torch.device | None = None) -> torch.Tensor:
    if aspect_ratio is None:
        aspect_ratio = float(width) / float(height)
    span_x = aspect_ratio / (1.0 + aspect_ratio)
    span_y = 1.0 / (1.0 + aspect_ratio)
    left_x = -span_x * (width - 1) / width
    right_x = span_x * (width - 1) / width
    top_y = -span_y * (height - 1) / height
    bottom_y = span_y * (height - 1) / height
    x_coords = torch.linspace(left_x, right_x, steps=width, dtype=dtype, device=device)
    y_coords = torch.linspace(top_y, bottom_y, steps=height, dtype=dtype, device=device)
    uu, vv = torch.meshgrid(x_coords, y_coords, indexing="xy")
    return torch.stack((uu, vv), dim=-1)


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(features, features, 3, 1, 1, bias=True)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.activation(x)
        out = self.conv1(out)
        out = self.activation(out)
        out = self.conv2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(self, features: int, has_residual: bool = True):
        super().__init__()
        self.has_residual = has_residual
        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(features)
        self.resConfUnit2 = ResidualConvUnit(features)
        self.out_conv = nn.Conv2d(features, features, 1, 1, 0, bias=True)

    def forward(self, *xs, size=None):
        output = xs[0]
        if self.has_residual:
            output = output + self.resConfUnit1(xs[1])
        output = self.resConfUnit2(output)
        modifier = {"scale_factor": 2} if size is None else {"size": size}
        output = F.interpolate(output, **modifier, mode="bilinear", align_corners=True)
        return self.out_conv(output)


class TransientMaskHead(nn.Module):
    """forward(tokens_list, image_hw, patch_start_idx) -> [B, S, 1, H, W] logits.

    tokens_list: 4 tensors [B, S, P, dim_in], the aggregator's intermediate layers 4/11/17/23 in order.
    """

    def __init__(self, dim_in: int = 2048, patch_size: int = 14, features: int = 256,
                 out_channels: Tuple[int, ...] = (256, 512, 1024, 1024), pos_embed: bool = True) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.pos_embed = pos_embed
        self.norm = nn.LayerNorm(dim_in)
        self.projects = nn.ModuleList([nn.Conv2d(dim_in, oc, kernel_size=1) for oc in out_channels])
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4),
            nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2),
            nn.Identity(),
            nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
        ])
        self.layer_rn = nn.ModuleList([nn.Conv2d(oc, features, 3, 1, 1, bias=False) for oc in out_channels])
        self.refinenet1 = FeatureFusionBlock(features)
        self.refinenet2 = FeatureFusionBlock(features)
        self.refinenet3 = FeatureFusionBlock(features)
        self.refinenet4 = FeatureFusionBlock(features, has_residual=False)
        self.output_conv1 = nn.Conv2d(features, features // 2, 3, 1, 1)
        self.output_conv2 = nn.Sequential(
            nn.Conv2d(features // 2, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1, 1, 0),
        )

    def forward(self, tokens_list: List[torch.Tensor], image_hw: Tuple[int, int],
                patch_start_idx: int = 0) -> torch.Tensor:
        assert len(tokens_list) == 4, f"expected 4 layers, got {len(tokens_list)}"
        H, W = image_hw
        patch_h, patch_w = H // self.patch_size, W // self.patch_size
        B, S = tokens_list[0].shape[:2]
        dtype = self.norm.weight.dtype

        out = []
        for dpt_idx, tokens in enumerate(tokens_list):
            x = tokens[:, :, patch_start_idx:].to(dtype)
            x = x.reshape(B * S, -1, x.shape[-1])
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape(B * S, -1, patch_h, patch_w)
            x = self.projects[dpt_idx](x)
            if self.pos_embed:
                x = self._apply_pos_embed(x, W, H)
            x = self.resize_layers[dpt_idx](x)
            out.append(x)

        layer_1, layer_2, layer_3, layer_4 = (rn(o) for rn, o in zip(self.layer_rn, out))
        path = self.refinenet4(layer_4, size=layer_3.shape[2:])
        path = self.refinenet3(path, layer_3, size=layer_2.shape[2:])
        path = self.refinenet2(path, layer_2, size=layer_1.shape[2:])
        path = self.refinenet1(path, layer_1)
        path = self.output_conv1(path)
        path = F.interpolate(path, (H, W), mode="bilinear", align_corners=True)
        logits = self.output_conv2(path)
        return logits.view(B, S, 1, H, W)

    def _apply_pos_embed(self, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:
        pos = create_uv_grid(x.shape[-1], x.shape[-2], aspect_ratio=W / H, dtype=x.dtype, device=x.device)
        pos = position_grid_to_embed(pos, x.shape[1]) * ratio
        pos = pos.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pos
