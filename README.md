# DriveWild3R: Feedforward Transient Removal and Compact Reconstruction of Multi-Traversal Driving Data

<a href="https://drivewild3r.github.io"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>
<a href="https://arxiv.org/abs/2611.39071"><img src="https://img.shields.io/badge/arXiv-2611.39071-b31b1b?logo=arxiv&logoColor=b31b1b" alt="arXiv 2611.39071"></a>
<a href="https://huggingface.co/DriveWild3R/DriveWild3R"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue" alt="DriveWild3R model on Hugging Face"></a>
<a href="https://huggingface.co/datasets/DriveWild3R/DriveWild3R-Bench"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-DriveWild3R--Bench-blue" alt="DriveWild3R-Bench on Hugging Face"></a>

Finn Köhler<sup>1*</sup>, Chensheng Peng<sup>1*</sup>, Jerry Shang<sup>1</sup>, Aaditya Agnihotri<sup>1</sup>,
Thomas Monninger<sup>2</sup>, Quentin Herau<sup>3</sup>, Masayoshi Tomizuka<sup>1</sup>, Wei Zhan<sup>3,1</sup> <br />
<sup>1</sup>University of California, Berkeley &nbsp; <sup>2</sup>Mercedes-Benz Research &amp; Development North America &nbsp; <sup>3</sup>Applied Intuition &nbsp; <sup>*</sup>Equal contribution

<p align="center">
<img src="assets/teaser.jpg" width="100%" alt="Left: two drives along the same road with different traffic. Center: the combined Gaussian scene with the vehicles removed. Right: novel views rendered in the colors of two reference images">
</p>

**One transient-free scene from multiple drives.** Two traversals of the same road see different traffic (left).
DriveWild3R combines them in a single feedforward pass into one shared Gaussian scene without the vehicles (center).
Novel views of that scene can be rendered in the lighting and color of any reference image (right, references
inset), while the geometry stays the same.

## Overview

Multi-traversal drives observe the same road block under changing traffic and lighting, which gives more
observations from more viewpoints than single-traversal data. Existing feedforward 3D Gaussian Splatting methods
reconstruct a scene within seconds. On such data, however, they either reproduce the transient vehicles in their
input views or bake them into the scene as ghosting artifacts.

We present **DriveWild3R**, a feedforward framework that reconstructs a shared, transient-free scene with
controllable lighting from multi-traversal driving data. We first add to the feedforward predictor a **mask head**
that explicitly identifies transient objects, and an **entropy-aware sampling** strategy that greatly reduces
redundant Gaussians. We then introduce a **lighting branch** that combines per-image lighting embeddings with
per-Gaussian features to transfer the color pattern of any target image. To further improve quality, a **two-stage
recurrent refiner** corrects first the geometry and then the appearance of the initial prediction.

To evaluate reconstruction quality and transient removal directly, we curate **DriveWild3R-Bench**, a simulated
benchmark with traffic-free ground truth under diverse lighting and weather. On it, DriveWild3R beats the strongest
feedforward baseline by 3.9 dB PSNR on traffic regions. On the real-world MTGS and Ithaca365 datasets, DriveWild3R
achieves the lowest LPIPS and the highest PSNR.

## Method

<p align="center">
<img src="assets/model.png" width="100%" alt="DriveWild3R model overview">
</p>

### What this repository runs

Given a handful of calibrated images of a road segment, possibly from different drives with different traffic,
weather and lighting, DriveWild3R predicts one static Gaussian scene in a single pass, with no per-scene
optimisation:

1. **Backbone.** Wild3R (a VGGT-based feed-forward reconstructor) with low-rank adapters and a fine-tuned depth
   head. Depth is lifted with the *given* cameras, so the scene is metric and in your world frame.
2. **Transient masks.** A small head on the backbone's tokens marks vehicles, pedestrians and other transients.
3. **Sampler.** Entropy-based sampling picks which pixels become Gaussians. This is where the number of Gaussians
   is set.
4. **Compact head.** Predicts Gaussian attributes for the sampled pixels only, sized for that sparsity.
5. **Refiner** (optional). A recurrent render–compare–update loop in the style of ReSplat, running on backbone
   features through a light adapter. Geometry passes first, colour passes after.
6. **Lighting.** A per-view appearance code and a small colour network move the Gaussians' colours to the lighting
   of reference images, or leave them as observed.

## Getting started

### 1. Install

Linux with an NVIDIA GPU. Tested with Python 3.11, PyTorch 2.7.1 (CUDA 12.8) and gsplat 1.5.3.

```bash
git clone https://github.com/DriveWild3R/DriveWild3R.git && cd DriveWild3R
conda create -n drivewild3r python=3.11 -y && conda activate drivewild3r
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
pip install --no-build-isolation git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3
cd third_party/pointops && python setup.py install && cd ../..
```

gsplat and pointops compile CUDA code, so `CUDA_HOME` must point to a CUDA 12.8 toolkit. If your system has none,
install one into the environment first:

```bash
conda install -c conda-forge cuda-version=12.8 cuda-nvcc cuda-cudart-dev cuda-cccl     libcusparse-dev libcublas-dev libcusolver-dev libcurand-dev
export CUDA_HOME=$CONDA_PREFIX
```

### 2. Run

```bash
python -m drivewild3r --scene path/to/scene --out path/to/output
```

All weights are downloaded on the first run and cached (about 3.5 GB):

| weights | from | used for |
|---|---|---|
| DriveWild3R (ours) | [`DriveWild3R/DriveWild3R`](https://huggingface.co/DriveWild3R/DriveWild3R) | everything trained for DriveWild3R |
| Wild3R | [`yutofurutani/Wild3R`](https://huggingface.co/yutofurutani/Wild3R) | backbone |
| ResNet-18 | `torchvision` (ImageNet) | refiner features |
| DINOv2-S/14 | `timm` | lighting features |
| SegFormer-B2 | `transformers` | sky segmentation |

The scene directory (camera format under [Inputs](#inputs)):

```
scene/
├── images/                  context images
├── cameras.json             their cameras
├── references/              optional  images showing the lighting the result should have
├── reference_cameras.json   optional  cameras of the reference images
├── render_cameras.json      optional  views to render
└── masks/                   optional  your own transient masks (same file stems as the images, non-zero = transient)
```

Every part can be passed on its own instead (`--images`, `--cameras`, `--references`, `--reference-cameras`,
`--render-cameras`, `--masks`).

Options:

| option | default | meaning |
|---|---|---|
| `--num-gaussians N` | 200704 | Gaussian budget. Trained range is roughly 100k–400k. The realised count differs from N by a fraction of a percent because the sampler draws at random. |
| `--refine-steps K` | 2 | Refinement steps: K geometry passes, then K colour passes. Trained with K = 2. |
| `--no-refine` | off | Skip the refiner and return the compact head's Gaussians (still relit). |

Others: `--seed`, `--sky none` (no sky segmentation), `--weights` and `--wild3r-weights` (local weight files instead
of downloading), `--device`.

Writes:

```
output/
├── gaussians.ply     standard 3D Gaussian Splatting file (SH degree 3), in the world frame of your cameras
├── renders/          the render cameras; if none were given, the context views as a check
├── masks/            the transient masks that were used
└── info.json         Gaussian count, per-stage timings, settings
```

### From Python

```python
import drivewild3r as dw

model = dw.DriveWild3R.from_pretrained()

context = dw.load_views("scene/cameras.json", "scene/images")
references = dw.load_views("scene/reference_cameras.json", "scene/references")   # or load_image_set(dir)[0], or None

scene = model.reconstruct(context, references, num_gaussians=200_704, refine=True, refine_steps=2)

scene.save_ply("gaussians.ply")
novel = dw.load_views("scene/render_cameras.json", need_images=False)
images = scene.render(novel).color.clamp(0, 1)          # [N,3,448,448]
gaussians = scene.world_gaussians()                     # dict of tensors: means, covariances, scales, ...
```

## DriveWild3R-Bench

[DriveWild3R-Bench](https://huggingface.co/datasets/DriveWild3R/DriveWild3R-Bench) renders CARLA road locations twice
along the same camera poses, with and without traffic, so transient removal is scored against pixel-aligned
traffic-free ground truth. One command downloads it (57 GB), runs DriveWild3R on every split, scores the renders and
prints the table of the paper:

```bash
pip install -e ".[bench]"
python -m drivewild3r.bench --out bench_out                          # 173 held-out + 50 input-view splits
python -m drivewild3r.bench --out bench_out --splits hard            # one level: easy, medium, hard, input_views
python -m drivewild3r.bench --out other --renders other/renders      # score another method's renders
```

Renders of other methods go to `<renders>/<split id with / replaced by __>/<drive>_<frame>.png` (448 x 448, the
rectified centre crop). Scores per split are written to `<out>/scores/`, the table to `<out>/results.md`. The protocol
is described on the dataset card.

## Inputs

### Images

Any size and aspect ratio. Each image is resized so that its short side is 448 pixels and centre-cropped to
448 × 448, which is what the models were trained on; content outside that crop is not used. Images must be
undistorted (pinhole). Use at least two context views; the models were trained with 8.

### Cameras

One JSON file per image set:

```json
{
  "fx": 1545.0, "fy": 1545.0, "cx": 960.0, "cy": 560.0,
  "frames": [
    {"file": "cam_f0_000123.jpg", "c2w": [[1, 0, 0, 0.0], [0, 1, 0, 0.0], [0, 0, 1, 0.0], [0, 0, 0, 1]]},
    {"file": "cam_f0_000131.jpg", "c2w": [[...], [...], [...], [0, 0, 0, 1]], "fx": 1550.2}
  ]
}
```

- `c2w`: camera-to-world, **OpenCV convention** (x right, y down, z forward), translation in **metres**. Poses in
  the OpenGL / NeRF convention need their y and z axes flipped first.
- `fx fy cx cy` (or a 3 × 3 `K`): pinhole intrinsics in pixels **of the image file as stored**. Top-level values
  are defaults; a frame can override them. The crop to 448 × 448 is accounted for internally.
- `file`: relative to the image directory.
- Render cameras need no image: give `width` and `height` (top level or per frame) and optionally a `name`. They
  are rendered at 448 × 448 with the same centre crop.

Poses must be metric and mutually consistent across drives, as from a calibrated, localised vehicle. The scale of
the scene is recovered from them, and the refiner works in metres. An example is in
[examples/cameras.json](examples/cameras.json).

### Reference images (lighting)

The Gaussians' colours are predicted as lit in the context views. Reference images tell the pipeline which
lighting the result should have, for example a few frames of the drive you want to render.

| you give | what happens |
|---|---|
| nothing | Colours stay as observed. With context from several drives, each Gaussian keeps the lighting of the view it came from. |
| reference images | The mean appearance code of the references sets the target lighting; all Gaussians are relit to it. |
| reference images **and** their cameras | As above, and the refiner's colour passes compare the scene against the reference frames directly (at most 16 of them, evenly spaced). This is the full model. |

Reference frames only ever influence colour. Geometry is final before they are used.

### Transient masks

By default the masks come from the mask head. To use your own (for instance from a segmentation model, or to
exclude the ego vehicle's bonnet), put one mask image per context image into `masks/`.

## Repository layout

```
drivewild3r/
├── pipeline.py        DriveWild3R.from_pretrained / reconstruct, Scene
├── weights.py         our weights file, downloads of the base weights, assembly
├── cli.py             python -m drivewild3r
├── io.py              images, camera files, .ply
├── bench.py           DriveWild3R-Bench: download, run, score
├── backbone.py        Wild3R encoder parts, LoRA, calibrated depth lifting, compact Gaussian head
├── mask_head.py       transient-mask head
├── sampler.py         entropy sampling and the Gaussian budget
├── adapter.py         backbone features -> refiner condition features
├── refiner/           update networks, kNN, the refinement loop
├── lighting.py        appearance encoder, colour network, relighting of SH
├── renderer.py        gsplat rasterisation
├── gaussians.py       Gaussian container and geometry helpers
└── third_party/vggt/  VGGT aggregator and heads as used by Wild3R
third_party/pointops/  CUDA kNN extension
tests/                 unit tests and a random-weight end-to-end test (`pytest tests`)
assets/                README figures
```

## Acknowledgements and licences

DriveWild3R builds on [Wild3R](https://github.com/furuSchool/wild3r),
[AnySplat](https://github.com/InternRobotics/AnySplat), [VGGT](https://github.com/facebookresearch/vggt),
[ReSplat](https://github.com/cvg/resplat), SparseSplat (entropy sampling),
[gsplat](https://github.com/nerfstudio-project/gsplat), [DINOv2](https://github.com/facebookresearch/dinov2) and
[Pointcept](https://github.com/Pointcept/Pointcept) (pointops). Code taken from these projects keeps its original
licence headers; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Some of it, and some of the pretrained
weights, carry non-commercial terms.

- **Code:** MIT ([LICENSE](LICENSE)), except the third-party files listed in THIRD_PARTY_NOTICES.md, which keep
  their own licences.
- **Our weights** (`drivewild3r.safetensors`): [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
  They were trained from Wild3R / VGGT and ReSplat weights and on data with non-commercial share-alike terms
  (nuPlan, Ithaca365, DL3DV). The base weights downloaded at run time remain under their publishers' terms.

## Citation

```bibtex
@article{koehler2026drivewild3r,
  title   = {DriveWild3R: Feedforward Transient Removal and Compact Reconstruction of Multi-Traversal Driving Data},
  author  = {K{\"o}hler, Finn and Peng, Chensheng and Shang, Jerry and Agnihotri, Aaditya and Monninger, Thomas and Herau, Quentin and Tomizuka, Masayoshi and Zhan, Wei},
  journal = {arXiv preprint arXiv:2611.39071},
  year    = {2026}
}
```
