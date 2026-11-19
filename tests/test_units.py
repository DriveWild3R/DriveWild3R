"""Fast CPU tests of the pieces that have a closed-form answer."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drivewild3r import gaussians as G  # noqa: E402
from drivewild3r import io, sampler  # noqa: E402
from drivewild3r.refiner import knn as knn_mod  # noqa: E402
from drivewild3r.refiner.refine import gather_weights, project, sample_maps  # noqa: E402


# ----------------------------------------------------------------------------------------- sampler
def test_entropy_closed_forms():
    rng = np.random.default_rng(0)
    flat = np.zeros((64, 64, 3), np.uint8)
    noise = np.repeat(rng.integers(0, 256, (64, 64, 1), dtype=np.uint8), 3, 2)       # gray noise
    e = sampler.entropy_map(np.stack([flat, noise]), "cpu")
    c = sampler.WINDOW // 2
    assert e[0].max() == 0.0                                           # constant window: exactly 0 bits
    cap = np.log2(sampler.WINDOW ** 2)
    assert 0.95 * cap < e[1][c:-c, c:-c].mean() <= cap                 # iid noise: close to log2(49)


@pytest.mark.parametrize("budget", [500, 2000])
def test_budget_is_met(budget):
    rng = np.random.default_rng(1)
    ent = rng.random((2, 64, 64)).astype(np.float32) * 5
    keep, P, tau = sampler.sample(ent, budget, seed=0)
    assert abs(P.sum() - budget) < 1.0                                 # expected count is exact
    assert abs(keep.sum() - budget) < 5 * np.sqrt(budget)              # realised count: one Bernoulli draw
    keep2, _, _ = sampler.sample(ent, budget, seed=0)
    assert np.array_equal(keep, keep2)                                 # deterministic for a seed


def test_sample_edge_cases():
    ent = np.ones((1, 8, 8), np.float32)
    keep, P, tau = sampler.sample(ent, 10_000)
    assert keep.all() and tau == float("inf")
    with pytest.raises(ValueError):
        sampler.sample(np.zeros((1, 8, 8), np.float32), 10)
    d = sampler.density_channels(*sampler.sample(np.random.default_rng(0).random((2, 32, 32)).astype(np.float32), 200)[:2])
    assert d.shape == (1, 2, 2, 32, 32) and float(d[:, :, 1].max()) <= 1


def test_class_weights():
    img = (np.random.default_rng(0).random((1, 32, 32, 3)) * 255).astype(np.uint8)
    sky = np.zeros((1, 32, 32), bool); sky[:, :8] = True
    m0 = sampler.sampling_map(img, "cpu")
    m1 = sampler.sampling_map(img, "cpu", sky=sky, sky_weight=0.1)
    assert np.allclose(m1[sky], 0.1 * m0[sky]) and np.array_equal(m1[~sky], m0[~sky])


# ---------------------------------------------------------------------------------------------- io
def test_crop_intrinsics_follow_the_pixels(tmp_path):
    """A 3D point must land on the same image content before and after resize + centre crop."""
    for (w, h) in ((1920, 1080), (600, 800), (448, 448)):
        K = np.array([[1000.0, 0, w / 2 + 13], [0, 990.0, h / 2 - 7], [0, 0, 1]])
        Kc = io.crop_intrinsics(K, w, h)
        nw, nh, left, top = io.crop_geometry(w, h)
        X = np.array([0.3, -0.2, 5.0])
        u, v = (K @ X)[:2] / X[2]
        uc, vc = (Kc @ X)[:2] / X[2]
        assert np.allclose([uc, vc], [u * nw / w - left, v * nh / h - top])


def test_load_views(tmp_path):
    Image.fromarray(np.zeros((120, 200, 3), np.uint8)).save(tmp_path / "a.png")
    Image.fromarray(np.full((120, 200), 255, np.uint8)).save(tmp_path / "a_mask.png")
    cam = {"fx": 100, "fy": 100, "cx": 100, "cy": 60,
           "frames": [{"file": "a.png", "c2w": np.eye(4).tolist()},
                      {"name": "n", "width": 200, "height": 120, "c2w": np.eye(4)[:3].tolist()}]}
    (tmp_path / "c.json").write_text(json.dumps(cam))
    with pytest.raises(FileNotFoundError):
        io.load_views(tmp_path / "c.json")
    v = io.load_views(tmp_path / "c.json", need_images=False)
    assert len(v) == 2 and v.images is None and v.names == ["a", "n"]
    assert np.allclose(v.K[0], v.K[1]) and np.isclose(v.K[0, 1, 2], 224.0)
    cam["frames"] = cam["frames"][:1]
    (tmp_path / "c.json").write_text(json.dumps(cam))
    v = io.load_views(tmp_path / "c.json")
    assert v.images.shape == (1, 448, 448, 3) and v.image_tensor("cpu").shape == (1, 3, 448, 448)
    bad = dict(cam, frames=[{"file": "a.png", "c2w": (2 * np.eye(4)).tolist()}])
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        io.load_views(tmp_path / "bad.json")


def test_write_ply(tmp_path):
    n = 10
    io.write_ply(tmp_path / "g.ply", torch.randn(n, 3), torch.rand(n, 3) + 0.1,
                 torch.nn.functional.normalize(torch.randn(n, 4), dim=-1), torch.rand(n), torch.randn(n, 3, 16))
    raw = (tmp_path / "g.ply").read_bytes()
    header, body = raw.split(b"end_header\n")
    assert b"element vertex 10" in header and header.count(b"property float") == 62
    assert len(body) == n * 62 * 4


# --------------------------------------------------------------------------------------- gaussians
def test_covariance_round_trip():
    torch.manual_seed(0)
    q = torch.nn.functional.normalize(torch.randn(100, 4), dim=-1)
    s = torch.rand(100, 3) + 0.05
    cov = G.build_covariance(s, q)
    s2, q2 = G.covariance_to_scale_rotation(cov)
    assert torch.allclose(G.build_covariance(s2, q2), cov, atol=1e-5)
    R = G.quaternion_to_matrix(q)
    assert torch.allclose(G.quaternion_to_matrix(G.matrix_to_quaternion(R)), R, atol=1e-5)


# ----------------------------------------------------------------------------------------- refiner
def test_knn_fallback_matches_brute_force():
    torch.manual_seed(0)
    p = torch.randn(3000, 3)
    idx = knn_mod._knn_torch(8, p, pairs_per_chunk=1e5)
    ref = torch.cdist(p.double(), p.double()).topk(8, dim=1, largest=False).indices
    assert (idx[:, 0] == torch.arange(3000)).all()                     # the point itself comes first
    assert (idx == ref).float().mean() > 0.999


def test_projection_gather_reads_the_right_pixel():
    """A Gaussian at the unprojection of pixel (x, y) of a view must read that view's map at (x, y)."""
    h = w = 32
    K = torch.tensor([[[1.2, 0, 0.5], [0, 1.2, 0.5], [0, 0, 1]]])       # normalised
    E = torch.eye(4)[None]
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    z = torch.full((h, w), 4.0)
    X = torch.stack([(xs - 0.5 * w) / (1.2 * w) * z, (ys - 0.5 * h) / (1.2 * h) * z, z], -1).reshape(-1, 3)
    grid, zz, inside = project(X, E, K, h, w)
    assert inside.all() and torch.allclose(zz, z.reshape(1, -1))
    maps = torch.arange(h * w, dtype=torch.float32).reshape(1, 1, h, w)
    g, wgt = gather_weights(X, E, K, z[None])
    assert torch.allclose(sample_maps(maps, g, wgt)[:, 0], maps.flatten(), atol=1e-3)
    behind = X.clone(); behind[:, 2] += 3.0                              # occluded by the rendered surface
    _, wgt_b = gather_weights(behind, E, K, z[None])
    assert torch.allclose(wgt_b.sum(0), torch.ones(h * w))               # fallback: never left without a view
