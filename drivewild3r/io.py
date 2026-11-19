"""Reading images and cameras, writing Gaussians and renders.

Camera file (JSON), the only format the pipeline reads:

    {
      "fx": 1545.0, "fy": 1545.0, "cx": 960.0, "cy": 560.0,      # optional defaults for every frame
      "frames": [
        {"file": "000123.jpg", "c2w": [[r11, r12, r13, tx], [..], [..], [0, 0, 0, 1]]},
        {"file": "000131.jpg", "c2w": [...], "fx": ..., "fy": ..., "cx": ..., "cy": ...},
        ...
      ]
    }

  c2w          camera-to-world, 4x4, OpenCV convention (x right, y down, z forward), translation in METRES
  fx fy cx cy  pinhole intrinsics in pixels of the image file as stored on disk (no distortion: undistort first);
               a 3x3 matrix under "K" is accepted instead
  file         image file name, relative to the image directory
  width height only needed for cameras without an image file (novel views to render)

The models work on 448 x 448 images: every image is resized so that its short side is 448 and centre-cropped,
and its intrinsics are adjusted to match.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch
from PIL import Image

SIZE = 448
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ----------------------------------------------------------------------------------------- images
def crop_geometry(width: int, height: int, size: int = SIZE):
    """Resize (short side -> size) and centre crop. Returns (new_w, new_h, left, top)."""
    if width > height:
        nw, nh = int(width * (size / height)), size
    else:
        nw, nh = size, int(height * (size / width))
    return nw, nh, (nw - size) // 2, (nh - size) // 2


def resize_crop(img: Image.Image, size: int = SIZE, nearest: bool = False) -> Image.Image:
    """Short side -> size, centre crop to size x size. `nearest` for label maps."""
    nw, nh, left, top = crop_geometry(*img.size, size)
    img = img.resize((nw, nh), Image.NEAREST) if nearest else img.resize((nw, nh))
    return img.crop((left, top, left + size, top + size))


def load_image(path, size: int = SIZE) -> tuple[np.ndarray, tuple[int, int]]:
    """-> (uint8 RGB [size,size,3], (original width, original height))."""
    img = Image.open(path).convert("RGB")
    return np.asarray(resize_crop(img, size)), img.size


def crop_intrinsics(K: np.ndarray, width: int, height: int, size: int = SIZE) -> np.ndarray:
    """Pixel intrinsics of the original image -> pixel intrinsics of its resized, centre-cropped version."""
    nw, nh, left, top = crop_geometry(width, height, size)
    sx, sy = nw / width, nh / height
    out = np.array(K, dtype=np.float64)
    out[0, 0] *= sx; out[0, 2] = out[0, 2] * sx - left
    out[1, 1] *= sy; out[1, 2] = out[1, 2] * sy - top
    out[0, 1] *= sx
    return out


def list_images(directory) -> List[Path]:
    files = sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not files:
        raise FileNotFoundError(f"no images in {directory}")
    return files


def load_mask(path, size: int = SIZE) -> np.ndarray:
    """Transient mask image (non-zero = transient), resized and cropped like its image -> bool [size,size]."""
    return np.asarray(resize_crop(Image.open(path).convert("L"), size, nearest=True)) > 0


# ---------------------------------------------------------------------------------------- cameras
@dataclass
class Views:
    """A set of views after preprocessing. Cameras refer to the 448 x 448 crops."""
    c2w: np.ndarray                                   # [N,4,4] camera-to-world, OpenCV, metres
    K: np.ndarray                                     # [N,3,3] pixels of the crop
    names: List[str]
    images: np.ndarray | None = None                  # uint8 [N,448,448,3]; None for render-only cameras
    masks: np.ndarray | None = None                   # bool [N,448,448] transient masks supplied by the user

    def __len__(self):
        return len(self.names)

    def image_tensor(self, device) -> torch.Tensor:
        """[N,3,448,448] float in [0,1]."""
        return torch.from_numpy(self.images).to(device).permute(0, 3, 1, 2).float() / 255

    def normalized_K(self, size: int = SIZE) -> np.ndarray:
        K = self.K.copy()
        K[:, 0] /= size
        K[:, 1] /= size
        return K


def _intrinsics(frame: dict, defaults: dict, where: str) -> np.ndarray:
    if "K" in frame or "K" in defaults:
        K = np.asarray(frame.get("K", defaults.get("K")), np.float64)
        if K.shape != (3, 3):
            raise ValueError(f"{where}: 'K' must be 3x3")
        return K
    vals = {k: frame.get(k, defaults.get(k)) for k in ("fx", "fy", "cx", "cy")}
    missing = [k for k, v in vals.items() if v is None]
    if missing:
        raise ValueError(f"{where}: missing intrinsics {missing} (give fx, fy, cx, cy or K)")
    fx, fy, cx, cy = (float(vals[k]) for k in ("fx", "fy", "cx", "cy"))
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)


def _pose(frame: dict, where: str) -> np.ndarray:
    c2w = np.asarray(frame.get("c2w"), np.float64)
    if c2w.shape == (3, 4):
        c2w = np.vstack([c2w, [0, 0, 0, 1]])
    if c2w.shape != (4, 4):
        raise ValueError(f"{where}: 'c2w' must be a 4x4 (or 3x4) camera-to-world matrix")
    R = c2w[:3, :3]
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0:
        raise ValueError(f"{where}: the rotation part of 'c2w' is not a proper rotation matrix")
    return c2w


def load_views(camera_file, image_dir=None, mask_dir=None, need_images: bool = True) -> Views:
    """Read a camera file and the images it names.

    image_dir defaults to the directory of the camera file. With need_images=False, frames may omit "file" and
    give "width" / "height" instead (cameras to render from)."""
    camera_file = Path(camera_file)
    spec = json.loads(camera_file.read_text())
    frames = spec["frames"] if isinstance(spec, dict) else spec
    defaults = spec if isinstance(spec, dict) else {}
    if not frames:
        raise ValueError(f"{camera_file}: no frames")
    image_dir = Path(image_dir) if image_dir is not None else camera_file.parent
    c2w, Ks, names, images, masks = [], [], [], [], []
    for i, fr in enumerate(frames):
        where = f"{camera_file.name} frame {i}"
        path = image_dir / fr["file"] if "file" in fr else None
        if path is not None and path.exists():
            img, (w, h) = load_image(path)
            images.append(img)
        elif need_images:
            raise FileNotFoundError(f"{where}: image {path} not found" if path else f"{where}: no 'file'")
        else:
            try:
                w, h = int(fr.get("width", defaults.get("width"))), int(fr.get("height", defaults.get("height")))
            except TypeError:
                raise ValueError(f"{where}: a camera without an image file needs 'width' and 'height'") from None
        if mask_dir is not None:
            stem = Path(fr["file"]).stem
            cand = [p for p in Path(mask_dir).glob(stem + ".*") if p.suffix.lower() in IMAGE_EXT]
            if not cand:
                raise FileNotFoundError(f"{where}: no mask for {fr['file']} in {mask_dir}")
            masks.append(load_mask(cand[0]))
        c2w.append(_pose(fr, where))
        Ks.append(crop_intrinsics(_intrinsics(fr, defaults, where), w, h))
        names.append(Path(fr["file"]).stem if "file" in fr else fr.get("name", f"view_{i:04d}"))
    have_all = len(images) == len(frames)
    return Views(c2w=np.stack(c2w), K=np.stack(Ks), names=names,
                 images=np.stack(images) if have_all else None,
                 masks=np.stack(masks) if masks else None)


def load_image_set(source) -> tuple[np.ndarray, List[str]]:
    """Images without cameras (lighting references). source: a directory or a list of files."""
    files = list_images(source) if isinstance(source, (str, Path)) and Path(source).is_dir() \
        else [Path(p) for p in ([source] if isinstance(source, (str, Path)) else source)]
    return np.stack([load_image(p)[0] for p in files]), [p.stem for p in files]


# ----------------------------------------------------------------------------------------- output
def save_image(path, chw: torch.Tensor) -> None:
    """[3,H,W] float in [0,1] -> PNG."""
    a = (chw.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)


def save_mask(path, mask: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(mask, bool).astype(np.uint8) * 255).save(path)


def write_ply(path, means: torch.Tensor, scales: torch.Tensor, quats_xyzw: torch.Tensor, opacities: torch.Tensor,
              harmonics: torch.Tensor) -> None:
    """Standard 3D Gaussian Splatting .ply (graphdeco-inria layout): opacity as a logit, scales as log, rotation
    as a normalised (w, x, y, z) quaternion, SH as f_dc_0..2 and f_rest_* channel-major, SH degree 3."""
    n, K = len(means), harmonics.shape[-1]
    dc = harmonics[:, :, 0]
    rest = torch.zeros(n, 3, 15, dtype=harmonics.dtype, device=harmonics.device)
    rest[:, :, :min(15, K - 1)] = harmonics[:, :, 1:16]
    op = opacities.clamp(1e-6, 1 - 1e-6)
    q = quats_xyzw[:, [3, 0, 1, 2]]
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cols = [means, torch.zeros_like(means), dc, rest.reshape(n, 45), torch.log(op / (1 - op))[:, None],
            torch.log(scales.clamp_min(1e-10)), q]
    data = torch.cat([c.float() for c in cols], 1).cpu().numpy()
    names = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(45)] +
             ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
    assert data.shape[1] == len(names)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n" f"element vertex {n}\n" +
                 "".join(f"property float {x}\n" for x in names) + "end_header\n").encode())
        f.write(np.ascontiguousarray(data, dtype="<f4").tobytes())
