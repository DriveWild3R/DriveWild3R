# Third-party code and weights

This repository contains code from other projects. Each file keeps the licence header it came with; the terms of
the original projects apply to those parts. Check them before any use beyond research.

## Code in this repository

| location | origin | licence |
|---|---|---|
| `drivewild3r/third_party/vggt/` (aggregator, layers, camera / DPT heads, geometry and pose utilities) | [VGGT](https://github.com/facebookresearch/vggt) (Meta), as modified in [AnySplat](https://github.com/InternRobotics/AnySplat) and [Wild3R](https://github.com/furuSchool/wild3r) | VGGT License for the files with a Meta header (`LICENSE.VGGT`, including its Acceptable Use Policy); the ViT layers under `layers/` are from DINOv2, Apache 2.0; AnySplat's changes MIT (`LICENSE.AnySplat`) |
| `drivewild3r/third_party/vggt/heads/gs_head.py` | AnySplat / Wild3R `vggt_dpt_gs_head.py`, derived from DUSt3R (Naver) | CC BY-NC-SA 4.0 per its header (non-commercial, share-alike; `heads/LICENSE.DUSt3R`) |
| `drivewild3r/backbone.py`: `GaussianAdapter` | AnySplat `UnifiedGaussianAdapter` (from pixelSplat) | MIT |
| `drivewild3r/gaussians.py`: `quaternion_to_matrix`, `build_covariance` | pixelSplat / PyTorch3D | MIT / BSD |
| `drivewild3r/refiner/network.py` (point transformer, multi-view low-resolution attention, ResNet feature wrapper), `drivewild3r/renderer.py` (rasterisation call) | re-implemented after [ReSplat](https://github.com/cvg/resplat), with the same module names | MIT |
| `third_party/pointops/` | [Pointcept](https://github.com/Pointcept/Pointcept) pointops, as shipped with ReSplat | MIT (`third_party/pointops/LICENSE`) |
| `drivewild3r/sampler.py` | implements the entropy sampling of SparseSplat (Eq. 1–2); no code taken | – |

## Weights used at run time

`checkpoints/drivewild3r.safetensors` contains only weights trained for DriveWild3R. The pretrained models below are
not redistributed here; they are downloaded from their publishers at run time, under their own terms. Our weights were
trained starting from them and from ReSplat (LoRA on Wild3R, refiner modules fine-tuned from ReSplat) and are released
under CC BY-NC-SA 4.0.

| weights | source | note |
|---|---|---|
| Wild3R base model | `yutofurutani/Wild3R` on the Hugging Face hub | fine-tune of AnySplat, which starts from VGGT-1B; the terms of those models apply |
| DINOv2-S/14 with registers | `timm`: `vit_small_patch14_reg4_dinov2.lvd142m` | Apache 2.0 |
| SegFormer-B2 Cityscapes | `nvidia/segformer-b2-finetuned-cityscapes-1024-1024` | NVIDIA licence of that model (research use) |
| ResNet-18 trunk inside the refiner (frozen) | `torchvision`: `IMAGENET1K_V1` | BSD 3-Clause |
