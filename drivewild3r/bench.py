"""DriveWild3R-Bench: download, reconstruct, render and score, following the protocol of the dataset card
(https://huggingface.co/datasets/DriveWild3R/DriveWild3R-Bench).

    python -m drivewild3r.bench --out bench_out                       # all 173 held-out + 50 input-view splits
    python -m drivewild3r.bench --out bench_out --splits hard         # one level
    python -m drivewild3r.bench --out other --renders other/renders   # score another method's renders

Renders are named <out>/renders/<split id>/<drive>_<frame>.png, 448 x 448, for every scored target.
"""
from __future__ import annotations

import argparse
import json
import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import io
from .io import Views

REPO_ID = "DriveWild3R/DriveWild3R-Bench"
SPLIT_FILES = {"easy": "easy.json", "medium": "medium.json", "hard": "hard.json", "heldout": "all_heldout.json",
               "input_views": "input_views.json"}
SKY_ID = 10
TRANSIENT_IDS = np.arange(11, 19)
MIN_TRAFFIC_PIXELS = 50
METRICS = ("psnr_full", "lpips_full", "psnr_static", "lpips_static", "psnr_traffic")


# ------------------------------------------------------------------------------------------- data
def load_splits(root: Path, which: str) -> list:
    names = ["heldout", "input_views"] if which == "all" else [which]
    return [s for n in names for s in json.loads((root / "splits" / SPLIT_FILES[n]).read_text())]


def scene_dir(root: Path, split: dict) -> Path:
    return root / "extracted" / split["archive"][len("scenes/"):-len(".tar.gz")] / split["scene_folder"]


def download(root: Path, splits: list | None, revision: str | None = None) -> None:
    """Metadata, then the archives the splits need, each extracted once."""
    from huggingface_hub import hf_hub_download, snapshot_download
    repo = dict(repo_id=REPO_ID, repo_type="dataset", revision=revision, local_dir=root)
    snapshot_download(**repo, allow_patterns=["*.json", "common/*", "README.md"])
    for archive in sorted({s["archive"] for s in splits or []}):
        dest = root / "extracted" / archive[len("scenes/"):-len(".tar.gz")]
        if (dest / ".complete").exists():
            continue
        path = hf_hub_download(**repo, filename=archive)
        print(f"[bench] extracting {archive}", flush=True)
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(path) as tar:
            tar.extractall(dest, filter="data")
        (dest / ".complete").touch()
        Path(path).unlink()


class _Quaternion:
    """Stand-in for pyquaternion.Quaternion (w, x, y, z in `q`), so the pose files load without it."""

    def rotation_matrix(self) -> np.ndarray:
        w, x, y, z = np.asarray(self.q, float) / np.linalg.norm(self.q)
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class _PoseUnpickler(pickle.Unpickler):
    """Loads the types the pose files contain (numpy arrays, dates, quaternions) and nothing else."""

    def find_class(self, module, name):
        if (module, name) == ("pyquaternion.quaternion", "Quaternion"):
            return _Quaternion
        if (module, name) == ("datetime", "date") or (module.split(".")[0] == "numpy" and name in
                                                       ("_reconstruct", "ndarray", "dtype", "scalar")):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a pose file")


def camera_poses(scene: Path) -> dict:
    """token -> (c2w [4,4] OpenCV metres, K [3,3] raw pixels, distortion [5]) of CAM_F0."""
    with open(scene / "video_scene_dict.pkl", "rb") as f:
        d = _PoseUnpickler(f).load()
    out = {}
    for video in d.values():
        for fi in video["frame_infos"]:
            cam = fi["cams"]["CAM_F0"]
            s2e = np.eye(4)
            s2e[:3, :3] = cam["sensor2ego_rotation"].rotation_matrix()
            s2e[:3, 3] = cam["sensor2ego_translation"]
            out[fi["token"]] = (np.asarray(fi["ego2global"], float) @ s2e, np.asarray(cam["cam_intrinsic"], float),
                                np.asarray(cam["distortion"], float))
    return out


def rectify(img: Image.Image, K, D, labels: bool = False) -> Image.Image:
    """Undistort to the same pinhole K (labels with nearest neighbour, unlabeled border)."""
    import cv2
    a = np.asarray(img)
    if labels:
        mx, my = cv2.initUndistortRectifyMap(K, D, None, K, a.shape[1::-1], cv2.CV_32FC1)
        return Image.fromarray(cv2.remap(a, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255))
    return Image.fromarray(cv2.undistort(a, K, D, None, K))


def load_views(scene: Path, frames: list, poses: dict) -> Views:
    c2w, Ks, images = [], [], []
    for fr in frames:
        T, K, D = poses[fr["token"]]
        img = Image.open(scene / fr["image"]).convert("RGB")
        images.append(np.asarray(io.resize_crop(rectify(img, K, D))))
        Ks.append(io.crop_intrinsics(K, *img.size))
        c2w.append(T)
    return Views(c2w=np.stack(c2w), K=np.stack(Ks), names=[frame_name(f) for f in frames], images=np.stack(images))


def load_labels(scene: Path, image_path: str, K, D) -> np.ndarray:
    path = scene / image_path.replace("images/", "masks/", 1).replace("raw/", "raw/cityscape/", 1)
    lab = rectify(Image.open(path.with_suffix(".png")).convert("L"), K, D, labels=True)
    return np.asarray(io.resize_crop(lab, nearest=True))


def frame_name(fr: dict) -> str:
    return f"{fr['drive']}_{fr['frame']:04d}"


def references(split: dict) -> list:
    """Lighting references: the unscored targets, or every second target when all are scored (input views)."""
    unscored = [t for t in split["targets"] if not t["scored"]]
    return unscored or split["targets"][::2]


# ------------------------------------------------------------------------------------------ score
def masked_psnr(pred, gt, mask) -> float:
    d = ((pred - gt) ** 2)[mask]
    return float(10 * np.log10(1.0 / max(float(d.mean()), 1e-12))) if d.size else float("nan")


@torch.no_grad()
def masked_lpips(pred, gt, mask, net) -> float:
    dev = next(net.parameters()).device
    m = mask[..., None]
    a, b = (torch.from_numpy(x * m).permute(2, 0, 1)[None].float().to(dev) * 2 - 1 for x in (pred, gt))
    return float(net(a, b))


def score_split(split: dict, scene: Path, poses: dict, renders: Path, net) -> dict:
    rows = []
    for t in (t for t in split["targets"] if t["scored"]):
        _, K, D = poses[t["token"]]
        pred = np.asarray(Image.open(renders / f"{frame_name(t)}.png").convert("RGB"), np.float64) / 255
        gt = np.asarray(io.resize_crop(rectify(Image.open(scene / t["gt_image"]).convert("RGB"), K, D)), np.float64) / 255
        real, clean = load_labels(scene, t["image"], K, D), load_labels(scene, t["gt_image"], K, D)
        full = clean != SKY_ID
        static = full & ~np.isin(real, TRANSIENT_IDS)
        traffic = full & np.isin(real, TRANSIENT_IDS) & ~np.isin(clean, TRANSIENT_IDS)
        rows.append({"frame": frame_name(t),
                     "psnr_full": masked_psnr(pred, gt, full), "lpips_full": masked_lpips(pred, gt, full, net),
                     "psnr_static": masked_psnr(pred, gt, static), "lpips_static": masked_lpips(pred, gt, static, net),
                     "psnr_traffic": masked_psnr(pred, gt, traffic) if traffic.sum() >= MIN_TRAFFIC_PIXELS else float("nan")})
    mean = {k: float(np.nanmean([r[k] for r in rows])) if any(np.isfinite(r[k]) for r in rows) else float("nan")
            for k in METRICS}
    return {"id": split["id"], "level": split.get("level", "input_views"), "mean": mean, "frames": rows}


def table(results: list) -> str:
    groups = [(name, [r for r in results if r["level"] == lvl]) for name, lvl in
              (("Easy", "easy"), ("Medium", "medium"), ("Hard", "hard"))]
    groups.append(("All held-out", [r for r in results if r["level"] != "input_views"]))
    groups.append(("Input views", [r for r in results if r["level"] == "input_views"]))
    lines = ["| | splits | Full PSNR | Full LPIPS | Static PSNR | Static LPIPS | Traffic PSNR |", "|---|" + "---:|" * 6]
    for name, rs in groups:
        if rs:
            m = [np.nanmean([r["mean"][k] for r in rs]) for k in METRICS]
            lines.append(f"| {name} | {len(rs)} | {m[0]:.2f} | {m[1]:.3f} | {m[2]:.2f} | {m[3]:.3f} | {m[4]:.2f} |")
    return "\n".join(lines)


# -------------------------------------------------------------------------------------------- run
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m drivewild3r.bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("DriveWild3R-Bench"), help="dataset directory (downloaded into)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", choices=["all", *SPLIT_FILES], default="all")
    ap.add_argument("--renders", type=Path, help="score these renders instead of running DriveWild3R")
    ap.add_argument("--no-download", action="store_true", help="use --data as it is")
    ap.add_argument("--revision", help="dataset commit, for exact reproducibility")
    ap.add_argument("--num-gaussians", type=int, default=200_704)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--wild3r-weights", type=Path)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)

    if not args.no_download:
        download(args.data, None, args.revision)
    splits = load_splits(args.data, args.splits)
    if not args.no_download:
        download(args.data, splits, args.revision)

    import lpips
    net = lpips.LPIPS(net="alex", verbose=False).to(args.device).eval()
    model = None
    if args.renders is None:
        from .pipeline import DriveWild3R
        model = DriveWild3R.from_pretrained(args.weights, device=args.device, wild3r_weights=args.wild3r_weights)
    renders_root = args.renders or args.out / "renders"
    (args.out / "scores").mkdir(parents=True, exist_ok=True)

    results = []
    for i, split in enumerate(splits):
        sid = split["id"].replace("/", "__")
        score_file = args.out / "scores" / f"{sid}.json"
        if score_file.exists():
            results.append(json.loads(score_file.read_text()))
            continue
        scene = scene_dir(args.data, split)
        poses = camera_poses(scene)
        renders = renders_root / sid
        if model is not None:
            context = load_views(scene, split["context"], poses)
            refs = load_views(scene, references(split), poses)
            out = model.reconstruct(context, refs, num_gaussians=args.num_gaussians, verbose=False)
            scored = [t for t in split["targets"] if t["scored"]]
            colors = out.render(load_views(scene, scored, poses)).color
            for t, c in zip(scored, colors):
                io.save_image(renders / f"{frame_name(t)}.png", c)
        result = score_split(split, scene, poses, renders, net)
        score_file.write_text(json.dumps(result, indent=1))
        results.append(result)
        m = result["mean"]
        print(f"[bench] {i + 1}/{len(splits)} {split['id']}: full {m['psnr_full']:.2f} dB, "
              f"traffic {m['psnr_traffic']:.2f} dB", flush=True)

    summary = table(results)
    (args.out / "results.md").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
