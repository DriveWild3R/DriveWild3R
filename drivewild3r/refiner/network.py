"""Networks of the recurrent refiner: ReSplat's update modules, without the rest of ReSplat.

The refiner follows ReSplat (Xu et al.): render the current Gaussians, compare with the input views in a feature
space, and let a kNN point transformer predict an update of every Gaussian and of its hidden state. Only the
modules that take part in that update are built here; ReSplat's own image encoder and initial Gaussian head are
replaced by the DriveWild3R backbone and the feedback adapter. Module and parameter names match ReSplat's
`encoder.update_*`.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from .knn import knn

RESNET_CHANNELS = 64 + 64 + 128          # ResNet-18 features at 1/2, 1/4, 1/8


# ------------------------------------------------------------------------- kNN point transformer
class KNNAttention(nn.Module):
    def __init__(self, channels, proj_channels=None):
        super().__init__()
        c = proj_channels or channels
        self.c = c
        self.qkv = nn.Linear(channels, c * 3, bias=False)
        self.proj = nn.Linear(c, channels)

    def forward(self, x, idx):
        """x [N,C], idx [N,K] neighbour indices -> [N,C]."""
        x_q, x_k, x_v = torch.chunk(self.qkv(x), chunks=3, dim=-1)
        x_k, x_v = x_k[idx], x_v[idx]                                        # [N,K,c]
        scores = torch.matmul(x_q.unsqueeze(1), x_k.permute(0, 2, 1)) * self.c ** -0.5
        out = torch.matmul(torch.softmax(scores, dim=2), x_v).squeeze(1)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, channels, expansion=4):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels * expansion)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(channels * expansion, channels)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, channels, attn_proj_channels=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = KNNAttention(channels, attn_proj_channels)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = MLP(channels)

    def forward(self, x, idx):
        x = x + self.attn(self.norm1(x), idx)
        return x + self.mlp(self.norm2(x))


class PointTransformer(nn.Module):
    def __init__(self, channels, knn_samples=8, num_blocks=4, attn_proj_channels=None):
        super().__init__()
        self.knn_samples = knn_samples
        self.blocks = nn.ModuleList([TransformerBlock(channels, attn_proj_channels) for _ in range(num_blocks)])

    def neighbours(self, points):
        return knn(self.knn_samples, points)

    def forward(self, points, x, idx=None):
        """points [N,3], features [N,C]; idx: neighbours from an earlier call with the same points."""
        if idx is None:
            idx = self.neighbours(points)
        for blk in self.blocks:
            x = blk(x, idx)
        return x


class PointLinear(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)

    def forward(self, x):
        return self.linear(x)


# ------------------------------------------------------- multi-view attention on the render error
class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = torch.unbind(self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads), 2)
        x = F.scaled_dot_product_attention(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3))
        return self.proj(x.permute(0, 2, 1, 3).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, dim, ratio=4.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, int(dim * ratio))
        self.act = nn.GELU()
        self.fc2 = nn.Linear(int(dim * ratio), dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class MultiViewLowresAttn(nn.Module):
    """Attention across all views on a 4x-downsampled (pixel-unshuffled) copy of the latent maps."""

    def __init__(self, channels, down_factor=4):
        super().__init__()
        self.down_factor = down_factor
        self.proj1 = nn.Linear(channels * down_factor ** 2, channels)
        self.norm1 = nn.LayerNorm(channels)
        self.proj2 = nn.Linear(channels, channels * down_factor ** 2)
        self.norm2 = nn.LayerNorm(channels * down_factor ** 2)
        self.conv = nn.Conv2d(channels, channels, 3, 1, 1)
        self.attn = Block(channels, 4)

    def forward(self, x, v, h, w):
        """x [1, v*h*w, C] -> same shape."""
        residual = x
        d = self.down_factor
        c = x.shape[-1]
        x = x.reshape(v, h, w, c).permute(0, 3, 1, 2)
        x = F.pixel_unshuffle(x, d)                                           # [v, c d^2, h/d, w/d]
        x = x.permute(0, 2, 3, 1).reshape(1, v * (h // d) * (w // d), c * d * d)
        x = self.norm1(self.proj1(x))
        x = self.attn(x)
        x = self.norm2(self.proj2(x))
        x = x.reshape(v, h // d, w // d, c * d * d).permute(0, 3, 1, 2)
        x = self.conv(F.pixel_shuffle(x, d))
        x = x.permute(0, 2, 3, 1).reshape(1, v * h * w, c)
        return x + residual


class ResNetFeatures(nn.Module):
    """Frozen ImageNet ResNet-18 trunk (as in ReSplat): features at 1/2, 1/4 and 1/8 resolution."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.conv1, self.bn1, self.relu, self.maxpool = resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool
        self.layer1, self.layer2 = resnet.layer1, resnet.layer2

    def forward(self, x):
        out = []
        x = self.conv1(x)
        out.append(x)
        x = self.maxpool(self.relu(self.bn1(x)))
        x = self.layer1(x)
        out.append(x)
        x = self.layer2(x)
        out.append(x)
        return out


# ----------------------------------------------------------------------------------- the refiner
class RefinerNet(nn.Module):
    """ReSplat's `update_*` modules.

    Gaussian parameters seen by the update: means 3 + scales 3 + rotation 4 + opacity 1 + SH 3*(sh_degree+1)^2.
    """

    def __init__(self, sh_degree=3, cond_channels=512, state_channels=512, attn_proj_channels=64, knn_samples=8,
                 num_blocks=4, error_attn_blocks=1, latent_down=4, light_dim=70, clamp_min_scale=1e-6,
                 pretrained_resnet: bool = False):
        super().__init__()
        self.d_sh = (sh_degree + 1) ** 2
        self.latent_down = latent_down
        self.clamp_min_scale = clamp_min_scale
        n_gauss = 3 + 3 + 4 + 1 + 3 * self.d_sh
        self.update_proj = nn.Conv2d(cond_channels, state_channels, 1)
        self.update_rgb_error_proj = nn.Sequential(nn.Linear(3 * latent_down ** 2, RESNET_CHANNELS),
                                                   nn.LayerNorm(RESNET_CHANNELS))
        self.update_module = nn.Sequential(
            PointLinear(n_gauss + state_channels + RESNET_CHANNELS, state_channels),
            PointTransformer(state_channels, knn_samples, num_blocks, attn_proj_channels))
        self.update_head = nn.Sequential(
            nn.Linear(state_channels, state_channels), nn.GELU(),
            nn.Linear(state_channels, state_channels), nn.GELU(),
            nn.Linear(state_channels, state_channels), nn.GELU(),
            nn.Linear(state_channels, n_gauss))
        self.update_feature = ResNetFeatures(pretrained_resnet)
        self.update_error_attn = nn.ModuleList([MultiViewLowresAttn(RESNET_CHANNELS)
                                                for _ in range(error_attn_blocks)])
        # lighting input of the colour pass: [source code, target code, gamma, beta] per Gaussian
        self.update_light_proj = nn.Linear(light_dim, RESNET_CHANNELS)
        nn.init.zeros_(self.update_light_proj.weight)
        nn.init.zeros_(self.update_light_proj.bias)
        self.has_light_proj = False       # set once trained weights for it are loaded

