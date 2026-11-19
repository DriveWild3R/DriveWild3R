"""Command line: reconstruct one scene.

    python -m drivewild3r --scene path/to/scene --out path/to/output

A scene directory holds

    images/                   context images
    cameras.json              their calibrated cameras (format: drivewild3r/io.py, README)
    references/               optional: images that show the lighting the result should have
    reference_cameras.json    optional: cameras of the reference images (enables reference-aware colour refinement)
    render_cameras.json       optional: cameras to render the result from
    masks/                    optional: transient masks for the context images (non-zero = transient)

Every part can also be given explicitly (--images, --cameras, ...). Written to --out:

    gaussians.ply             the scene, standard 3D Gaussian Splatting format, in the world frame of the cameras
    renders/                  the render cameras; without any, the context views (as a check)
    masks/                    transient masks the pipeline used
    info.json                 Gaussian count, timings, settings
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import io
from .pipeline import DriveWild3R


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="drivewild3r", description="Feed-forward Gaussian reconstruction of a "
                                 "driving scene from calibrated images.")
    src = ap.add_argument_group("input")
    src.add_argument("--scene", type=Path, help="scene directory (see the layout in the README)")
    src.add_argument("--images", type=Path, help="directory of context images")
    src.add_argument("--cameras", type=Path, help="camera file of the context images")
    src.add_argument("--references", type=Path, help="directory of lighting reference images")
    src.add_argument("--reference-cameras", type=Path, help="camera file of the reference images")
    src.add_argument("--render-cameras", type=Path, help="camera file of the views to render")
    src.add_argument("--masks", type=Path, help="directory of transient masks for the context images "
                     "(replaces the predicted masks)")
    ap.add_argument("--out", type=Path, required=True, help="output directory")

    run = ap.add_argument_group("reconstruction")
    run.add_argument("--num-gaussians", type=int, default=200_704,
                     help="Gaussian budget (trained range: about 100k to 400k; default 200704)")
    run.add_argument("--refine-steps", type=int, default=2,
                     help="refinement steps: that many geometry passes, then as many colour passes (default 2)")
    run.add_argument("--no-refine", action="store_true", help="skip the refiner (compact head output, relit)")
    run.add_argument("--seed", type=int, default=0, help="seed of the sampler's random draw")

    mdl = ap.add_argument_group("model")
    mdl.add_argument("--weights", type=Path, default=None,
                     help="DriveWild3R weights (default: checkpoints/drivewild3r.safetensors)")
    mdl.add_argument("--wild3r-weights", type=Path, default=None,
                     help="local copy of the Wild3R base checkpoint (default: downloaded from the Hugging Face hub)")
    mdl.add_argument("--sky", choices=["segformer", "none"], default="segformer",
                     help="sky segmentation for the sampler (default: SegFormer-B2 from the Hugging Face hub)")
    mdl.add_argument("--device", default="cuda:0")
    return ap


def _resolve(args, ap):
    """Fill the explicit inputs from --scene where they were not given."""
    s = args.scene
    if s is not None:
        if not s.is_dir():
            ap.error(f"--scene {s} is not a directory")
        args.images = args.images or s / "images"
        args.cameras = args.cameras or s / "cameras.json"
        for name, default in (("references", s / "references"), ("reference_cameras", s / "reference_cameras.json"),
                              ("render_cameras", s / "render_cameras.json"), ("masks", s / "masks")):
            if getattr(args, name) is None and default.exists():
                setattr(args, name, default)
    if args.images is None or args.cameras is None:
        ap.error("give --scene, or both --images and --cameras")
    if args.reference_cameras is not None and args.references is None:
        ap.error("--reference-cameras needs --references")


def main(argv=None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    _resolve(args, ap)

    context = io.load_views(args.cameras, args.images, mask_dir=args.masks)
    references = None
    if args.reference_cameras is not None:
        references = io.load_views(args.reference_cameras, args.references)
    elif args.references is not None:
        references, _ = io.load_image_set(args.references)
    render_views = io.load_views(args.render_cameras, args.render_cameras.parent, need_images=False) \
        if args.render_cameras is not None else None

    model = DriveWild3R.from_pretrained(args.weights, device=args.device, sky=args.sky,
                                        wild3r_weights=args.wild3r_weights)
    scene = model.reconstruct(context, references, num_gaussians=args.num_gaussians, refine=not args.no_refine,
                              refine_steps=args.refine_steps, seed=args.seed)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    scene.save_ply(out / "gaussians.ply")
    views, prefix = (render_views, "") if render_views is not None else (context, "context_")
    r = scene.render(views)
    for name, img in zip(views.names, r.color):
        io.save_image(out / "renders" / f"{prefix}{name}.png", img)
    for name, m in zip(context.names, scene.transient_masks):
        io.save_mask(out / "masks" / f"{name}.png", m)
    info = dict(scene.info, device=torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else "cpu",
                inputs={k: str(v) if v is not None else None for k, v in
                        (("images", args.images), ("cameras", args.cameras), ("references", args.references),
                         ("reference_cameras", args.reference_cameras), ("render_cameras", args.render_cameras),
                         ("masks", args.masks))})
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(f"[drivewild3r] wrote {scene.info['num_gaussians']} Gaussians, {len(views)} renders -> {out}")


if __name__ == "__main__":
    main()
