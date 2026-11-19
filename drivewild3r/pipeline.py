"""DriveWild3R end to end: images + calibrated cameras -> a compact, refined, relit set of 3D Gaussians.

    model = DriveWild3R.from_pretrained("checkpoints/drivewild3r.safetensors")
    scene = model.reconstruct(context, references, num_gaussians=200_000, refine_steps=2)
    scene.save_ply("scene.ply")
    images = scene.render(novel_views)

Stages (all feed-forward, no per-scene optimisation):
    1  backbone          tokens and depth for the context views, depth lifted with the given cameras
    2  transient masks   mask head on the same tokens (or masks supplied by the user)
    3  sampler           entropy-based choice of the pixels that become Gaussians (the Gaussian budget)
    4  compact head      Gaussian attributes for the sampled pixels
    5  refiner           recurrent render-compare-update steps (optional)
    6  lighting          colours moved to the lighting of the reference images (or left in their own)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from . import io, sampler
from . import weights as W
from .adapter import FeedbackAdapter
from .backbone import Backbone
from .gaussians import Gaussians, covariance_to_scale_rotation, from_covariances, sh_frame_change
from .io import SIZE, Views
from .lighting import LightModel, SceneLight
from .mask_head import TransientMaskHead
from .refiner import Refiner, RefinerNet
from .renderer import Render, render_views

TRAINED_BUDGETS = (100_352, 401_408)       # range of Gaussian counts the compact head and refiner were trained on


@dataclass
class Scene:
    """A reconstructed scene. The Gaussians are kept in the frame they were refined in (the middle context
    camera's frame, metric); `world_gaussians`, `save_ply` and `render` take and return world-frame quantities."""
    gaussians: Gaussians
    work_from_world: np.ndarray                    # [4,4] rigid
    context: Views
    transient_masks: np.ndarray                    # bool [V,448,448], True = transient (as used by the pipeline)
    info: dict = field(default_factory=dict)

    @property
    def device(self):
        return self.gaussians.means.device

    @torch.no_grad()
    def render(self, views: Views, chunk: int = 2) -> Render:
        """Render at the given cameras. color [N,3,448,448] in [0,1] (clamp before saving), depth and alpha [N,448,448]."""
        dev = self.device
        T = torch.from_numpy(self.work_from_world).float().to(dev)
        extr = T @ torch.from_numpy(views.c2w).float().to(dev)
        intr = torch.from_numpy(views.normalized_K()).float().to(dev)
        return render_views(self.gaussians, extr, intr, (SIZE, SIZE), chunk=chunk)

    @torch.no_grad()
    def world_gaussians(self) -> dict:
        """Gaussians in the world frame of the input cameras: means [N,3], covariances [N,3,3], scales [N,3],
        rotations [N,4] (xyzw), opacities [N], harmonics [N,3,16] (rotated with the geometry)."""
        g = self.gaussians
        T = torch.from_numpy(self.work_from_world).double().to(self.device)
        R, t = T[:3, :3], T[:3, 3]
        means = (g.means[0].double() - t) @ R
        cov = R.T @ g.covariances[0].double() @ R
        sh = sh_frame_change(g.harmonics[0].double(), R)
        scales, quats = covariance_to_scale_rotation(cov)
        return {"means": means.float(), "covariances": cov.float(), "scales": scales, "rotations": quats,
                "opacities": g.opacities[0].float(), "harmonics": sh.float()}

    def save_ply(self, path) -> None:
        w = self.world_gaussians()
        io.write_ply(path, w["means"], w["scales"], w["rotations"], w["opacities"], w["harmonics"])


class DriveWild3R:
    def __init__(self, backbone: Backbone, mask_head: TransientMaskHead, adapter: FeedbackAdapter,
                 refiner_net: RefinerNet, light: LightModel, sampler_cfg: dict, device, sky=None,
                 mask_threshold: float = 0.5):
        self.device = torch.device(device)
        self.backbone = backbone.to(self.device).eval()
        self.mask_head = mask_head.to(self.device).eval()
        self.adapter = adapter.to(self.device).eval()
        self.refiner_net = refiner_net.to(self.device).eval()
        self.light = light.to(self.device).eval()
        self.refiner = Refiner(self.refiner_net)
        self.sampler_cfg = sampler_cfg
        self.sky = sky
        self.mask_threshold = mask_threshold

    # ------------------------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(cls, weights=None, device="cuda", sky: str = "segformer",
                        wild3r_weights=None) -> "DriveWild3R":
        """weights: drivewild3r.safetensors (default: checkpoints/drivewild3r.safetensors). The base weights
        (Wild3R, ResNet-18, DINOv2, with sky='segformer' SegFormer) are downloaded on first use and cached;
        `wild3r_weights` points to a local copy of the Wild3R checkpoint instead."""
        if sky not in ("segformer", "none"):
            raise ValueError("sky must be 'segformer' or 'none'")
        cfg, own = W.read_own(W.own_weights_file(weights))
        m, _ = W.assemble(cfg, own, W.wild3r_state(wild3r_weights))
        segmenter = None
        if sky == "segformer" and cfg["sampler"]["sky_weight"] != 1.0:
            from .sky import SkySegmenter
            segmenter = SkySegmenter(torch.device(device))
        return cls(m["backbone"], m["mask_head"], m["adapter"], m["refiner"], m["light"], cfg["sampler"], device,
                   segmenter, cfg["mask_threshold"])

    # ---------------------------------------------------------------------------------- inference
    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def predict_transients(self, images: torch.Tensor, tokens=None) -> np.ndarray:
        """Transient masks. images [N,3,448,448] in [0,1] -> bool [N,448,448]. Without `tokens` (patch tokens of
        the four aggregator layers) the views are passed through the aggregator in groups of 8."""
        H, W = images.shape[-2:]
        if tokens is not None:
            prob = torch.sigmoid(self.mask_head(tokens, (H, W))[0, :, 0])
            return (prob > self.mask_threshold).cpu().numpy()
        out = []
        for i in range(0, len(images), 8):
            toks, psi = self.backbone.aggregate(images[None, i:i + 8])
            prob = torch.sigmoid(self.mask_head([t[:, :, psi:] for t in toks], (H, W))[0, :, 0])
            out.append((prob > self.mask_threshold).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def reconstruct(self, context: Views, references=None, num_gaussians: int = 200_704, refine: bool = True,
                    refine_steps: int = 2, max_reference_views: int = 16, seed: int = 0,
                    verbose: bool = True) -> Scene:
        """
        context         context views with images and calibrated cameras (io.load_views)
        references      lighting references: None (colours stay as observed), an image array uint8 [R,448,448,3]
                        (lighting code only), or Views with cameras (code + reference-aware colour refinement)
        num_gaussians   Gaussian budget; the realised count differs by a fraction of a percent (random draw)
        refine          run the recurrent refiner
        refine_steps    refinement steps K: K geometry passes followed by K colour passes (trained with K = 2)
        """
        dev = self.device
        if context.images is None:
            raise ValueError("context views need images")
        V, H, W = len(context), SIZE, SIZE
        if refine and refine_steps < 1:
            raise ValueError("refine_steps must be >= 1 (use refine=False to skip refinement)")
        if num_gaussians < 1000:
            raise ValueError("num_gaussians is too small")
        log = (lambda *a: print("[drivewild3r]", *a, flush=True)) if verbose else (lambda *a: None)
        if not TRAINED_BUDGETS[0] * 0.9 <= num_gaussians <= TRAINED_BUDGETS[1] * 1.1:
            log(f"note: {num_gaussians} Gaussians is outside the trained range "
                f"({TRAINED_BUDGETS[0]}-{TRAINED_BUDGETS[1]}); expect lower quality")
        times, t0 = {}, time.perf_counter()

        def lap(name):
            nonlocal t0
            self._sync()
            times[name] = time.perf_counter() - t0
            t0 = time.perf_counter()

        # 1 backbone
        image = context.image_tensor(dev)[None]                                     # [1,V,3,H,W]
        enc = self.backbone.encode(image, context.c2w, context.K)
        lap("backbone")
        log(f"backbone: {V} views, scale {enc.scale:.3f} m per model unit")

        # 2 transient masks (True = transient)
        if context.masks is not None:
            transient = np.asarray(context.masks, bool)
        else:
            transient = self.predict_transients(image[0], enc.patch_tokens())
        lap("masks")

        # 3 sampler
        cfg = self.sampler_cfg
        sky = self.sky(image[0]) if self.sky is not None else None
        weighted = transient if sky is None else (transient & ~sky)
        dmap = sampler.sampling_map(context.images, dev, sky, weighted, cfg["sky_weight"], cfg["transient_weight"])
        keep, P, _ = sampler.sample(dmap, num_gaussians, seed, dev)
        pixel = torch.from_numpy(np.nonzero(keep.reshape(-1))[0]).to(dev)
        lap("sampler")

        # 4 compact head -> Gaussians in the metric world frame; adapter features for the refiner
        means, cov, opac, sh, head_feat = self.backbone.gaussians(enc, sampler.density_channels(keep, P), pixel)
        cond = self.adapter(enc.tokens[-1], enc.patch_start, head_feat) if refine else None
        scale = enc.scale
        del enc, head_feat
        lap("compact_head")
        log(f"compact head: {len(pixel)} Gaussians")

        # lighting codes
        e_src, loc = self.light.context(image[0])
        light = SceneLight(self.light.mlp, e_src, loc, pixel, H, W)
        ref_views = references if isinstance(references, Views) else None
        ref_images = None
        if ref_views is not None:
            if ref_views.images is None:
                raise ValueError("reference views need images")
            ref_images = ref_views.image_tensor(dev)
        elif references is not None:
            ref_images = torch.from_numpy(np.asarray(references)).to(dev).permute(0, 3, 1, 2).float() / 255
        e_ref = self.light.codes(ref_images).mean(0) if ref_images is not None else None
        lap("light_codes")

        # working frame of the refiner: the middle context camera, metric
        T = np.linalg.inv(context.c2w[V // 2])
        Tt = torch.from_numpy(T).float().to(dev)
        R, t = Tt[:3, :3], Tt[:3, 3]
        d_sh = self.refiner_net.d_sh
        g = from_covariances(means @ R.T + t, R @ cov @ R.T, opac.clamp(1e-6, 1 - 1e-6), sh[..., :d_sh])
        del means, cov, opac, sh

        # 5 refiner
        n_ref_used = 0
        if refine:
            ctx = {"extrinsics": (Tt @ torch.from_numpy(context.c2w).float().to(dev))[None],
                   "intrinsics": torch.from_numpy(context.normalized_K()).float().to(dev)[None], "image": image}
            static = torch.from_numpy(~transient).to(dev)[:, None]
            reference = None
            if ref_views is not None:
                n = len(ref_views)
                use = list(range(n))[::max(1, -(-n // max_reference_views))][:max_reference_views]
                n_ref_used = len(use)
                if ref_views.masks is not None:
                    ref_transient = np.asarray(ref_views.masks, bool)[use]
                else:
                    ref_transient = self.predict_transients(ref_images[use])
                reference = {
                    "extrinsics": (Tt @ torch.from_numpy(ref_views.c2w[use]).float().to(dev))[None],
                    "intrinsics": torch.from_numpy(ref_views.normalized_K()[use]).float().to(dev)[None],
                    "image": ref_images[use][None],
                    "mask": torch.from_numpy(~ref_transient).to(dev)[:, None]}
                lap("reference_masks")
            g = self.refiner(ctx, cond, g, refine_steps, context_mask=static, light=light, reference=reference,
                             e_reference=e_ref if reference is not None else None)
            del cond
            lap("refiner")
            log(f"refiner: {refine_steps} geometry + {refine_steps} colour passes"
                + (f", {n_ref_used} reference views" if n_ref_used else ""))

        # 6 lighting
        shf = g.harmonics[0].float()
        shf = light.relight(shf, e_ref) if e_ref is not None else light.relight_identity(shf)
        g = replace(g, harmonics=shf[None])
        lap("relight")

        info = {"num_gaussians": g.count, "requested_gaussians": int(num_gaussians), "context_views": V,
                "refined": bool(refine), "refine_steps": int(refine_steps) if refine else 0,
                "reference_images": 0 if ref_images is None else int(len(ref_images)),
                "reference_views_in_refiner": n_ref_used, "metres_per_model_unit": scale,
                "seconds": {k: round(v, 3) for k, v in times.items()}}
        return Scene(gaussians=g, work_from_world=T, context=context, transient_masks=transient, info=info)
