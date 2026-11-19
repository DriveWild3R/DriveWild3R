"""Lighting stage: move Gaussian colours from the lighting they were observed under to another one.

The geometry model only ever sees the context views and predicts each Gaussian's colour as lit in its source view.

    e_src[v] = AppearanceEncoder(context view v)           lighting the Gaussian's colour was observed under
    e_tgt    = AppearanceEncoder(reference image)          desired lighting
    f_i      = local feature of the Gaussian's source pixel (frozen DINOv2-S patch tokens, projected)
    (gamma_i, beta_i) = ColourMLP(e_src, e_tgt, f_i, c_i)   ->   c_i' = gamma_i * c_i + beta_i    (per channel)

c_i is the SH DC colour; the higher SH bands scale by gamma (`apply_to_sh`). The DINOv2 is frozen and separate
from the geometry backbone, so the two share nothing but the image.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DINO = "vit_small_patch14_reg4_dinov2.lvd142m"
DINO_RES = 448                                   # 32 x 32 patch grid
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
C0 = 0.28209479177387814                         # SH band-0 constant: colour = C0 * DC + 0.5
N_STATS = 3 + 3 + 5 + 48


class FrozenDino(nn.Module):
    """timm DINOv2-S/14 with registers. The weights come from the timm hub (downloaded once and cached)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        import timm
        self.m = timm.create_model(DINO, pretrained=pretrained, num_classes=0, dynamic_img_size=True).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.npre = self.m.num_prefix_tokens

    @torch.no_grad()
    def forward(self, img):
        """img [B,3,H,W] in [0,1] -> (cls [B,384], patch tokens [B,384,32,32])."""
        x = F.interpolate(img, size=(DINO_RES, DINO_RES), mode="bilinear", align_corners=False, antialias=True)
        x = (x - MEAN.to(x)) / STD.to(x)
        t = self.m.forward_features(x)
        g = DINO_RES // 14
        return t[:, 0], t[:, self.npre:].transpose(1, 2).reshape(len(t), -1, g, g)


def colour_stats(img):
    """Global colour statistics DINO is partly invariant to: per-channel mean / std, luminance quantiles and a 4x4
    grid of mean colours (coarse light layout). img [B,3,H,W] in [0,1] -> [B, 3+3+5+48]."""
    x = F.interpolate(img, size=(64, 64), mode="area")
    flat = x.flatten(2)
    lum = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).flatten(1)
    q = torch.quantile(lum, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=img.device), dim=1).T
    grid = F.adaptive_avg_pool2d(x, 4).flatten(1)
    return torch.cat([flat.mean(-1), flat.std(-1), q, grid], 1)


class AppearanceEncoder(nn.Module):
    """One image -> a d-dim lighting code. Input: DINO CLS + mean patch token + colour statistics."""

    def __init__(self, d=32, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(384 * 2 + N_STATS, width), nn.LayerNorm(width), nn.GELU(),
                                 nn.Linear(width, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, d))

    def forward(self, cls, patches, img):
        return self.net(torch.cat([cls, patches.mean((2, 3)), colour_stats(img)], 1))


class ColourMLP(nn.Module):
    """(e_src, e_tgt, local feature, colour) -> per-channel affine. Equal codes give (close to) the identity."""

    def __init__(self, d=32, d_loc=16, width=128):
        super().__init__()
        self.loc = nn.Linear(384, d_loc)
        self.net = nn.Sequential(nn.Linear(2 * d + d_loc + 3, width), nn.GELU(),
                                 nn.Linear(width, width), nn.GELU(), nn.Linear(width, 6))

    def local(self, patches):
        """[B,384,h,w] -> projected local feature map [B,d_loc,h,w] (sampled at each Gaussian's pixel later)."""
        return self.loc(patches.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(self, e_src, e_tgt, f, c):
        """All [..., C] with matching leading dims -> gamma, beta [..., 3]."""
        o = self.net(torch.cat([e_src, e_tgt, f, c], -1))
        return torch.exp(o[..., :3].clamp(-3, 3)), o[..., 3:]


class LightModel(nn.Module):
    """Frozen DINO + appearance encoder + colour MLP."""

    def __init__(self, d: int = 32, pretrained_dino: bool = True):
        super().__init__()
        self.dino = FrozenDino(pretrained_dino)
        self.enc = AppearanceEncoder(d)
        self.mlp = ColourMLP(d)

    @torch.no_grad()
    def codes(self, img, batch: int = 8):
        """Lighting code of each image. img [N,3,H,W] in [0,1] -> [N,d]."""
        out = []
        for i in range(0, len(img), batch):
            x = img[i:i + batch]
            cls, pt = self.dino(x)
            out.append(self.enc(cls, pt, x))
        return torch.cat(out)

    @torch.no_grad()
    def context(self, img):
        """Context views [V,3,H,W] -> (codes e_src [V,d], local feature maps [V,d_loc,32,32])."""
        cls, pt = self.dino(img)
        return self.enc(cls, pt, img), self.mlp.local(pt)


def apply_to_sh(sh, gamma, beta):
    """Per-Gaussian affine on SH [N,3,K]: colour' = gamma * colour + beta with colour = C0 * DC + 0.5 + view terms.
    gamma scales every band; the DC absorbs beta and the 0.5 offset: DC' = gamma * DC + (beta + 0.5 (gamma - 1)) / C0."""
    out = sh * gamma[..., None]
    out[..., 0] = out[..., 0] + (beta + 0.5 * (gamma - 1)) / C0
    return out


def gaussian_feats(loc, pixel, H, W):
    """Local feature of each Gaussian's source pixel. pixel = flat (view, y, x) index into the V context images of
    size H x W, loc [V, d_loc, h, w] -> [N, d_loc]."""
    v = pixel // (H * W)
    p = pixel % (H * W)
    gy = ((p // W).float() + 0.5) / H * 2 - 1
    gx = ((p % W).float() + 0.5) / W * 2 - 1
    out = torch.empty(len(pixel), loc.shape[1], device=loc.device, dtype=loc.dtype)
    for k in torch.unique(v).tolist():
        m = v == k
        grid = torch.stack([gx[m], gy[m]], -1)[None, None]
        out[m] = F.grid_sample(loc[k:k + 1], grid.to(loc.dtype), mode="bilinear", align_corners=False)[0, :, 0].T
    return out


class SceneLight:
    """Everything the relighting of one scene needs, computed once: the context codes, each Gaussian's source view
    and its local feature. The refiner relights the same cloud many times, so nothing here is recomputed."""

    def __init__(self, mlp: ColourMLP, e_src, loc, pixel, H: int, W: int):
        self.mlp = mlp
        self.e_src = e_src                               # [V,d]
        self.view = pixel // (H * W)                     # [N]
        self.feat = gaussian_feats(loc, pixel, H, W)     # [N,d_loc]

    def _affine(self, sh, e_tgt):
        es = self.e_src[self.view]
        et = e_tgt.expand_as(es) if e_tgt.dim() == 1 else e_tgt
        c = (C0 * sh[..., 0] + 0.5).clamp(0, 1)
        gam, bet = self.mlp(es, et, self.feat, c)
        return es, et, gam, bet

    def relight(self, sh, e_tgt):
        """SH [N,3,K]: each Gaussian from its source view's code to e_tgt ([d], or [N,d])."""
        _, _, gam, bet = self._affine(sh, e_tgt)
        return apply_to_sh(sh, gam, bet)

    def relight_to_view(self, sh, k: int):
        """Relight the cloud to context view k's own lighting."""
        return self.relight(sh, self.e_src[k])

    def relight_identity(self, sh):
        """No reference: every Gaussian is 'relit' to the code of its own source view."""
        return self.relight(sh, self.e_src[self.view])

    def features(self, sh, e_tgt):
        """Per-Gaussian lighting input of the refiner's colour pass: [source code, target code, gamma, beta]."""
        es, et, gam, bet = self._affine(sh, e_tgt)
        return torch.cat([es, et, gam, bet], -1)
