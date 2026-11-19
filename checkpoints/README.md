# Weights

## `drivewild3r.safetensors`

The weights trained for DriveWild3R, about 500 MB (132 M parameters), published as
[`DriveWild3R/DriveWild3R`](https://huggingface.co/DriveWild3R/DriveWild3R). `from_pretrained` uses this directory's
copy if there is one and otherwise downloads it from there. Nothing else is in the file:

| prefix | contents |
|---|---|
| `backbone.` | LoRA adapters of the aggregator (rank 16, all 48 blocks), fine-tuned depth head, compact Gaussian head |
| `mask_head.` | transient-mask head |
| `adapter.` | feedback adapter and its feature-normalisation constants |
| `refiner.` | the refiner modules that were fine-tuned |
| `light.` | appearance encoder and colour network |

The file's metadata holds the settings the parts were trained with (sampler, adapter size, LoRA rank, mask
threshold).

Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial, share-alike), because
the weights were trained from Wild3R / VGGT and ReSplat and on nuPlan, Ithaca365 and DL3DV data. The downloaded base
weights below are not part of this file and keep their own terms.

## Downloaded automatically

`DriveWild3R.from_pretrained` loads these first and puts our weights on top. They are fetched on first use and cached
(`~/.cache/huggingface`, `~/.cache/torch`):

| weights | source | size |
|---|---|---|
| Wild3R | `yutofurutani/Wild3R`, `checkpoints/wild3r_weights.ckpt` | 2.8 GB |
| ResNet-18 (frozen refiner trunk, identical to the one in ReSplat) | `torchvision`: `IMAGENET1K_V1` | 45 MB |
| DINOv2-S/14 with registers | `timm`: `vit_small_patch14_reg4_dinov2.lvd142m` | 0.1 GB |
| SegFormer-B2 Cityscapes | `nvidia/segformer-b2-finetuned-cityscapes-1024-1024` (skipped with `--sky none`) | 0.1 GB |

Every tensor of the model has to come from our file or from these downloads; loading fails otherwise. For offline use,
pass a local Wild3R checkpoint with `--wild3r-weights` (Python: `wild3r_weights=`); the others are cached after the
first run.
