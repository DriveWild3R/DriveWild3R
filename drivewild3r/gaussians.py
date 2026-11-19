"""Gaussian container and the small amount of geometry shared by every stage."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Gaussians:
    """A batch of 3D Gaussians. All tensors carry a leading batch dimension of 1.

    means [1,N,3], covariances [1,N,3,3], harmonics [1,N,3,K] (K = (sh_degree+1)^2), opacities [1,N],
    scales [1,N,3], rotations / rotations_unnorm [1,N,4] (xyzw).
    """
    means: Tensor
    covariances: Tensor
    harmonics: Tensor
    opacities: Tensor
    scales: Tensor | None = None
    rotations: Tensor | None = None
    rotations_unnorm: Tensor | None = None

    @property
    def count(self) -> int:
        return int(self.means.shape[1])


# https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/transforms/rotation_conversions.py
def quaternion_to_matrix(quaternions: Tensor, eps: float = 1e-8) -> Tensor:
    """[...,4] xyzw -> [...,3,3]."""
    i, j, k, r = torch.unbind(quaternions, dim=-1)
    two_s = 2 / ((quaternions * quaternions).sum(dim=-1) + eps)
    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(*o.shape[:-1], 3, 3)


def build_covariance(scale: Tensor, rotation_xyzw: Tensor) -> Tensor:
    """R diag(s)^2 R^T for scales [...,3] and xyzw quaternions [...,4]."""
    s = scale.diag_embed()
    rot = quaternion_to_matrix(rotation_xyzw)
    return rot @ s @ s.transpose(-1, -2) @ rot.transpose(-1, -2)


def matrix_to_quaternion(R: Tensor) -> Tensor:
    """[...,3,3] rotation -> xyzw quaternion, normalised."""
    m = R.reshape(-1, 3, 3)
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = torch.zeros(m.shape[0], 4, dtype=m.dtype, device=m.device)
    s = t > 0
    r = torch.sqrt(1 + t[s]) * 2
    q[s, 3] = 0.25 * r
    q[s, 0] = (m[s, 2, 1] - m[s, 1, 2]) / r
    q[s, 1] = (m[s, 0, 2] - m[s, 2, 0]) / r
    q[s, 2] = (m[s, 1, 0] - m[s, 0, 1]) / r
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        sel = (~s) & (m[:, i, i] >= m[:, j, j]) & (m[:, i, i] >= m[:, k, k])
        if not sel.any():
            continue
        r = torch.sqrt(1 + m[sel, i, i] - m[sel, j, j] - m[sel, k, k]) * 2
        q[sel, i] = 0.25 * r
        q[sel, j] = (m[sel, j, i] + m[sel, i, j]) / r
        q[sel, k] = (m[sel, k, i] + m[sel, i, k]) / r
        q[sel, 3] = (m[sel, k, j] - m[sel, j, k]) / r
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def covariance_to_scale_rotation(cov: Tensor) -> tuple[Tensor, Tensor]:
    """Symmetric PSD [N,3,3] -> scales [N,3] (standard deviations) and xyzw quaternions [N,4]."""
    evals, evecs = torch.linalg.eigh(cov.double())
    flip = torch.tensor([-1.0, 1.0, 1.0], device=cov.device, dtype=evecs.dtype)
    evecs = torch.where(torch.linalg.det(evecs)[:, None, None] < 0, evecs * flip, evecs)
    return evals.clamp_min(0).sqrt().float(), matrix_to_quaternion(evecs).float()


def from_covariances(means: Tensor, cov: Tensor, opacities: Tensor, harmonics: Tensor) -> Gaussians:
    """Unbatched means [N,3], world covariances [N,3,3], opacities [N], SH [N,3,K] -> Gaussians whose
    scales / quaternions describe that same world covariance (what the refiner updates)."""
    sc, q = covariance_to_scale_rotation(cov)
    return Gaussians(means=means[None], covariances=build_covariance(sc, q)[None], harmonics=harmonics[None],
                     opacities=opacities[None], scales=sc[None], rotations=q[None], rotations_unnorm=q[None])


def sh_frame_change(sh: Tensor, R: Tensor) -> Tensor:
    """Re-express view-dependent SH [N,3,K] when the world is rotated back by R^T.

    A cloud stored in a frame x' = R x + t evaluates colour at directions d' = R d. Moving its geometry back
    without this leaves the bands >= 1 tied to the wrong directions. Fitted per band in gsplat's own basis (the
    rasteriser that draws these splats) by least squares over sampled directions: find X with
    Y_l(R d) = Y_l(d) X for all d, then c' = c X^T.
    """
    from gsplat import spherical_harmonics
    dev, K = sh.device, sh.shape[-1]
    deg = int(round(K ** 0.5)) - 1
    gen = torch.Generator(device="cpu").manual_seed(0)
    d = torch.randn(4096, 3, generator=gen, dtype=torch.float64)
    d = (d / d.norm(dim=-1, keepdim=True)).to(dev)

    def basis(dirs):                                   # [N, K] via one-hot coefficients
        eye = torch.eye(K, device=dev, dtype=torch.float32)
        cols = [spherical_harmonics(deg, dirs.float(), eye[k][None, :, None].expand(len(dirs), K, 3))[:, 0]
                for k in range(K)]
        return torch.stack(cols, -1).double()

    B, BR = basis(d), basis(d @ R.T.double().to(dev))  # rows: Y(d), Y(R d)
    out = sh.clone()
    for l in range(1, deg + 1):
        s = slice(l * l, (l + 1) ** 2)
        X = torch.linalg.lstsq(B[:, s], BR[:, s]).solution
        assert float((B[:, s] @ X - BR[:, s]).abs().max()) < 1e-4, f"SH band {l} not closed under rotation"
        out[..., s] = (sh[..., s].double() @ X.T).to(sh.dtype)
    return out
