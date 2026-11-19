"""End-to-end run of the whole pipeline with RANDOM weights: no checkpoint and no dataset needed.

It checks that every stage builds, that a weights file loads on top of the base weights, and that tensors flow from
images to a .ply and renders. The output is meaningless; this is an installation check, not a quality check.

    pytest tests/test_pipeline_smoke.py -s                 # mock rasteriser, runs anywhere (GPU if there is one)
    DRIVEWILD3R_TEST_GSPLAT=1 pytest tests/test_pipeline_smoke.py -s      # real gsplat rasteriser (needs CUDA)

Holds the 1.2 B-parameter backbone twice (the random base weights and the loaded model), so it needs a machine
with plenty of RAM, ideally a GPU server.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

timm = pytest.importorskip("timm")

import drivewild3r  # noqa: E402
from drivewild3r import io, pipeline, renderer  # noqa: E402
from drivewild3r import weights as W  # noqa: E402
from drivewild3r.adapter import FeedbackAdapter  # noqa: E402
from drivewild3r.backbone import Backbone, add_lora  # noqa: E402
from drivewild3r.lighting import C0, LightModel  # noqa: E402
from drivewild3r.mask_head import TransientMaskHead  # noqa: E402
from drivewild3r.refiner import RefinerNet, network  # noqa: E402

REAL_GSPLAT = os.environ.get("DRIVEWILD3R_TEST_GSPLAT") == "1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def mock_rasterization(means, opacities, colors, viewmats, Ks, width, height, **kw):
    """Nearest-pixel point splat with the call signature of gsplat.rendering.rasterization (RGB+ED)."""
    V = viewmats.shape[1]
    rc = torch.zeros(1, V, height, width, 4, device=means.device)
    ra = torch.zeros(1, V, height, width, 1, device=means.device)
    rgb = (C0 * colors[0, :, 0, :] + 0.5).clamp(0, 1)
    for v in range(V):
        X = means[0] @ viewmats[0, v, :3, :3].T + viewmats[0, v, :3, 3]
        z = X[:, 2]
        uv = (X / z.clamp_min(1e-6)[:, None]) @ Ks[0, v].T
        x, y = uv[:, 0].round().long(), uv[:, 1].round().long()
        ok = (z > 0.1) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
        order = torch.argsort(z[ok], descending=True)          # nearest written last
        xi, yi = x[ok][order], y[ok][order]
        rc[0, v, yi, xi, :3] = (rgb[ok] * opacities[0, ok, None])[order]
        rc[0, v, yi, xi, 3] = z[ok][order]
        ra[0, v, yi, xi, 0] = opacities[0, ok][order]
    return rc, ra, {}


CFG = {"sampler": {"sky_weight": 0.1, "transient_weight": 0.1}, "adapter": {"width": 512, "blocks": 2},
       "light_dim": 32, "mask_threshold": 0.5, "lora": {"rank": 16, "alpha": 16.0}, "base_weights": {}}


@torch.no_grad()
def random_weights(path: Path) -> dict:
    """Write a random DriveWild3R weights file. Returns the random Wild3R state it builds on (shares memory with the
    backbone built here, so only one copy of the 1.2 B parameters exists until the model is loaded)."""
    bb = Backbone()
    wild3r = {f"{n}.{k}": v for n in W.WILD3R_PARTS for k, v in getattr(bb, n).state_dict().items()}
    add_lora(bb.aggregator, CFG["lora"]["rank"], CFG["lora"]["alpha"])
    own = {}
    for n, p in bb.aggregator.named_parameters():
        if n.endswith((".A.weight", ".B.weight")):
            own[f"backbone.aggregator.{n}"] = p.normal_(std=1e-3) if n.endswith(".B.weight") else p
    for part in ("depth_head", "gaussian_param_head"):
        own.update({f"backbone.{part}.{k}": v for k, v in getattr(bb, part).state_dict().items()})
    adapter = FeedbackAdapter(CFG["adapter"])
    adapter.a_std.fill_(1.0)
    adapter.b_std.fill_(1.0)
    refiner = RefinerNet()
    for m in (refiner.update_head[-1], refiner.update_light_proj):    # zero-initialised: give the update something
        torch.nn.init.normal_(m.weight, std=1e-3)
    light = LightModel(CFG["light_dim"], pretrained_dino=False)
    for name, module, skip in (("mask_head", TransientMaskHead(), ()), ("adapter", adapter, ()),
                               ("refiner", refiner, ("update_feature.",)), ("light", light, ("dino.",))):
        own.update({f"{name}.{k}": v for k, v in module.state_dict().items() if not k.startswith(skip)})
    W.write_own(path, CFG, own)
    return wild3r


def write_scene(root: Path, n_ctx=3, n_ref=2):
    rng = np.random.default_rng(0)
    w, h = 640, 480
    K = dict(fx=500.0, fy=500.0, cx=320.0, cy=240.0)

    def image(i):
        yy, xx = np.mgrid[0:h, 0:w]
        base = np.stack([xx / w, yy / h, 0.5 + 0.5 * np.sin(xx / 20 + i)], -1)
        tex = rng.random((h, w, 3)) * (xx[..., None] > w / 2)          # flat half, textured half
        return (np.clip(0.6 * base + 0.4 * tex, 0, 1) * 255).astype(np.uint8)

    def pose(i, side=0.0):
        c2w = np.eye(4)
        c2w[:3, 3] = [side, 0.0, 1.5 * i]                              # driving forward along +z
        return c2w.tolist()

    (root / "images").mkdir(parents=True)
    (root / "references").mkdir()
    frames = []
    for i in range(n_ctx):
        Image.fromarray(image(i)).save(root / "images" / f"ctx_{i}.jpg")
        frames.append({"file": f"ctx_{i}.jpg", "c2w": pose(i)})
    (root / "cameras.json").write_text(json.dumps({**K, "frames": frames}))
    frames = []
    for i in range(n_ref):
        Image.fromarray(image(10 + i)).save(root / "references" / f"ref_{i}.jpg")
        frames.append({"file": f"ref_{i}.jpg", "c2w": pose(i + 0.5, side=0.3)})
    (root / "reference_cameras.json").write_text(json.dumps({**K, "frames": frames}))
    (root / "render_cameras.json").write_text(json.dumps(
        {**K, "width": w, "height": h, "frames": [{"name": "novel_0", "c2w": pose(1.2, side=-0.4)}]}))
    return root


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ckpt")
    mp = pytest.MonkeyPatch()
    create = timm.create_model
    mp.setattr(timm, "create_model", lambda name, pretrained=True, **kw: create(name, pretrained=False, **kw))
    if not REAL_GSPLAT:
        mp.setattr(renderer, "_rasterization", mock_rasterization)
    resnet18 = network.resnet18
    mp.setattr(network, "resnet18", lambda weights=None: resnet18())
    out = tmp / "drivewild3r.safetensors"
    wild3r = random_weights(out)                                       # 1.2 B parameters: kept in memory
    mp.setattr(W, "wild3r_state", lambda path=None: wild3r)
    m = drivewild3r.DriveWild3R.from_pretrained(out, device=DEVICE, sky="none")
    wild3r.clear()
    yield m
    mp.undo()


@pytest.fixture(scope="module")
def scene_dir(tmp_path_factory):
    return write_scene(tmp_path_factory.mktemp("scene"))


def check(scene, n):
    g = scene.gaussians
    assert abs(g.count - n) < 0.05 * n
    for t in (g.means, g.covariances, g.harmonics, g.opacities, g.scales):
        assert torch.isfinite(t).all()
    assert g.harmonics.shape[-2:] == (3, 16)
    assert float(g.opacities.min()) >= 0 and float(g.opacities.max()) <= 1


def test_reference_views(model, scene_dir, tmp_path):
    """Full path: references with cameras -> reference-aware colour passes."""
    ctx = io.load_views(scene_dir / "cameras.json", scene_dir / "images")
    refs = io.load_views(scene_dir / "reference_cameras.json", scene_dir / "references")
    scene = model.reconstruct(ctx, refs, num_gaussians=20_000, refine_steps=1)
    check(scene, 20_000)
    assert scene.info["reference_views_in_refiner"] == 2
    novel = io.load_views(scene_dir / "render_cameras.json", need_images=False)
    r = scene.render(novel)
    assert r.color.shape == (1, 3, 448, 448) and torch.isfinite(r.color).all()
    if REAL_GSPLAT:                                    # the SH rotation of the export goes through gsplat
        scene.save_ply(tmp_path / "g.ply")
        assert (tmp_path / "g.ply").stat().st_size > 20_000 * 62 * 4 * 0.9


def test_reference_images_only(model, scene_dir):
    ctx = io.load_views(scene_dir / "cameras.json", scene_dir / "images")
    refs, _ = io.load_image_set(scene_dir / "references")
    scene = model.reconstruct(ctx, refs, num_gaussians=20_000, refine_steps=2)
    check(scene, 20_000)
    assert scene.info["reference_images"] == 2 and scene.info["reference_views_in_refiner"] == 0


def test_no_refine_no_reference(model, scene_dir):
    ctx = io.load_views(scene_dir / "cameras.json", scene_dir / "images")
    scene = model.reconstruct(ctx, None, num_gaussians=30_000, refine=False)
    check(scene, 30_000)
    assert scene.info["refined"] is False
    # Gaussians come back at the positions the backbone lifted them to: in front of some context camera
    w2c = np.linalg.inv(ctx.c2w)
    T = torch.from_numpy(np.linalg.inv(scene.work_from_world)).float().to(scene.device)
    world = scene.gaussians.means[0] @ T[:3, :3].T + T[:3, 3]
    z = torch.stack([world @ torch.from_numpy(m[:3, :3].T).float().to(world.device) +
                     torch.from_numpy(m[:3, 3]).float().to(world.device) for m in w2c])[..., 2]
    assert float((z.max(0).values > 0).float().mean()) > 0.99


@pytest.mark.skipif(REAL_GSPLAT, reason="CLI is exercised with the mock rasteriser only")
def test_cli(model, scene_dir, tmp_path, monkeypatch):
    from drivewild3r import cli, gaussians
    monkeypatch.setattr(drivewild3r.DriveWild3R, "from_pretrained", classmethod(lambda cls, *a, **k: model))
    monkeypatch.setattr(pipeline, "sh_frame_change", lambda sh, R: sh)        # needs gsplat's SH kernel
    cli.main(["--scene", str(scene_dir), "--out", str(tmp_path / "out"), "--num-gaussians", "20000",
              "--refine-steps", "1"])
    out = tmp_path / "out"
    assert (out / "gaussians.ply").exists() and (out / "renders" / "novel_0.png").exists()
    assert len(list((out / "masks").glob("*.png"))) == 3
    info = json.loads((out / "info.json").read_text())
    assert info["refined"] and info["reference_views_in_refiner"] == 2
