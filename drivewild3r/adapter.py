"""Feedback adapter: turns features the backbone already computes into the condition features the recurrent
refiner starts from (its initial per-Gaussian state), replacing the refiner's own image encoder.

    aggregator tokens [V,2048,32,32]  +  compact-head features [V,128,H/4,W/4]   ->   condition [V,512,H/4,W/4]
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(32, c), nn.GroupNorm(32, c)
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        h = self.c1(F.gelu(self.n1(x)))
        return x + self.c2(F.gelu(self.n2(h)))


class CondAdapter(nn.Module):
    """The token map is bilinearly upsampled to the head grid: the output has to be at H/4, and the head feature
    is already there at full spatial fidelity, so only the coarse global stream is resized."""

    def __init__(self, c_tok=2048, c_head=128, c_out=512, width=512, blocks=2):
        super().__init__()
        self.tok_proj = nn.Conv2d(c_tok, width, 1)
        self.head_proj = nn.Conv2d(c_head, width, 1)
        self.blocks = nn.ModuleList([ResBlock(width) for _ in range(blocks)])
        self.out = nn.Conv2d(width, c_out, 1)

    def forward(self, tok, head):
        t = F.interpolate(tok.float(), size=head.shape[-2:], mode="bilinear", align_corners=False)
        x = self.tok_proj(t) + self.head_proj(head.float())
        for b in self.blocks:
            x = b(x)
        return self.out(x)


class FeedbackAdapter(nn.Module):
    """CondAdapter plus the per-channel constants that bring the compact head's features to the statistics the
    adapter was trained on."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.net = CondAdapter(**cfg)
        for k in ("a_mean", "a_std", "b_mean", "b_std"):
            self.register_buffer(k, torch.zeros(1, self.net.head_proj.in_channels, 1, 1))

    @torch.no_grad()
    def forward(self, last_tokens, patch_start: int, head_feat):
        """last_tokens [1,V,P,2048] (final aggregator layer), head_feat [V,128,H/4,W/4] -> [V,512,H/4,W/4]."""
        t = last_tokens[0, :, patch_start:, :].float()
        V, P, C = t.shape
        s = int(round(P ** 0.5))
        tok = t.reshape(V, s, s, C).permute(0, 3, 1, 2).contiguous()
        # half-precision round trips as in training: the features were stored in fp16 at each of these points
        head = (head_feat.half().float() - self.a_mean) / self.a_std * self.b_std + self.b_mean
        return self.net(tok.half(), head.half()).half()
