"""Where the weights come from.

`drivewild3r.safetensors` holds only the weights trained for DriveWild3R; it is taken from checkpoints/ if it is
there, else from DriveWild3R/DriveWild3R on the Hugging Face hub. Everything else is downloaded from its
original publisher on first use and cached:

    Wild3R           yutofurutani/Wild3R (Hugging Face)        aggregator, camera head
    ResNet-18        torchvision, ImageNet                     frozen feature trunk of the refiner
    DINOv2-S/14      timm                                      lighting features
    SegFormer-B2     transformers (sky.py)                     sky segmentation, optional

`assemble` loads the downloaded weights first and puts ours on top. Every tensor of the model must come from one of
the two, so a missing download is an error, not a silently random layer.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .adapter import FeedbackAdapter
from .backbone import Backbone, add_lora
from .lighting import LightModel
from .mask_head import TransientMaskHead
from .refiner import RefinerNet

WEIGHTS_FORMAT = "drivewild3r-3"
DEFAULT_WEIGHTS = Path("checkpoints/drivewild3r.safetensors")
DRIVEWILD3R_HUB = ("DriveWild3R/DriveWild3R", "drivewild3r.safetensors")
WILD3R_HUB = ("yutofurutani/Wild3R", "checkpoints/wild3r_weights.ckpt")
BASE_WEIGHTS = {"wild3r": "/".join(WILD3R_HUB), "resnet18": "torchvision IMAGENET1K_V1",
                "dinov2": "timm vit_small_patch14_reg4_dinov2.lvd142m"}
PARTS = ("backbone", "mask_head", "adapter", "refiner", "light")
WILD3R_PARTS = ("aggregator", "camera_head", "depth_head")


# ------------------------------------------------------------------------------------------- files
def hub_file(path, hub, name: str) -> Path:
    """A local file if given, else the Hugging Face hub file (downloaded once, then cached)."""
    if path is not None:
        if not Path(path).exists():
            raise FileNotFoundError(f"{name} checkpoint {path} not found")
        return Path(path)
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(*hub))


def own_weights_file(path=None) -> Path:
    if path is not None:
        return hub_file(path, None, "DriveWild3R")
    if DEFAULT_WEIGHTS.exists():
        return DEFAULT_WEIGHTS
    return hub_file(None, DRIVEWILD3R_HUB, "DriveWild3R")


def _torch_load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def wild3r_state(path=None) -> dict:
    """Aggregator, camera head and depth head of the released Wild3R model, keyed as in `Backbone`."""
    sd = _torch_load(hub_file(path, WILD3R_HUB, "Wild3R"))
    sd = sd.get("state_dict", sd)
    sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}
    out = {}
    for name in WILD3R_PARTS:
        pre = f"encoder.{name}."
        sub = {f"{name}.{k[len(pre):]}": v for k, v in sd.items() if k.startswith(pre)}
        if not sub:
            raise KeyError(f"the Wild3R checkpoint holds no '{pre}*' weights")
        out.update(sub)
    return out


def read_own(path) -> tuple[dict, dict]:
    """(config, tensors) of a drivewild3r.safetensors file."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
    if meta.get("format") != WEIGHTS_FORMAT:
        raise ValueError(f"{path} is not a DriveWild3R weights file ({WEIGHTS_FORMAT})")
    return json.loads(meta["config"]), load_file(str(path))


def write_own(path, cfg: dict, own: dict) -> None:
    from safetensors.torch import save_file
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in own.items()}, str(path),
              metadata={"format": WEIGHTS_FORMAT, "config": json.dumps(cfg)})


# ---------------------------------------------------------------------------------------- assembly
def _part(own: dict, name: str) -> dict:
    pre = name + "."
    return {k[len(pre):]: v for k, v in own.items() if k.startswith(pre)}


def _overlay(module, own: dict, base_keys: set, name: str, strict: bool, optional=()) -> None:
    keys = set(module.state_dict())
    unknown = sorted(set(own) - keys)
    if unknown:
        raise KeyError(f"{name}: the weights file has {len(unknown)} tensors this model does not know, e.g. "
                       f"{unknown[:3]}")
    missing = sorted(k for k in keys - set(own) - base_keys if not k.startswith(optional))
    if strict and missing:
        raise KeyError(f"{name}: {len(missing)} tensors come from neither the weights file nor the downloaded base "
                       f"weights, e.g. {missing[:3]}")
    module.load_state_dict(own, strict=False)


def assemble(cfg: dict, own: dict, wild3r: dict, strict: bool = True):
    """All networks: downloaded base weights first, our weights on top.

    Returns (modules {part: nn.Module}, base_keys {part: set of tensor names filled from the base weights}).
    strict=False skips the check that every tensor is covered."""
    backbone = Backbone()
    for name in WILD3R_PARTS:
        getattr(backbone, name).load_state_dict(_part(wild3r, name), strict=True)
    if cfg["lora"]:
        add_lora(backbone.aggregator, cfg["lora"]["rank"], cfg["lora"]["alpha"])
    bb_base = {k for k in backbone.state_dict() if k.split(".")[0] in WILD3R_PARTS
               and not k.endswith((".A.weight", ".B.weight"))}

    refiner = RefinerNet(pretrained_resnet=True)
    refiner_base = {k for k in refiner.state_dict() if k.startswith("update_feature.")}

    light = LightModel(cfg["light_dim"], pretrained_dino=True)
    light_base = {k for k in light.state_dict() if k.startswith("dino.")}

    modules = {"backbone": backbone, "mask_head": TransientMaskHead(), "adapter": FeedbackAdapter(cfg["adapter"]),
               "refiner": refiner, "light": light}
    base_keys = {"backbone": bb_base, "mask_head": set(), "adapter": set(), "refiner": refiner_base, "light": light_base}
    for name in PARTS:
        _overlay(modules[name], _part(own, name), base_keys[name], name, strict,
                 optional=("update_light_proj.",) if name == "refiner" else ())
    refiner.has_light_proj = "refiner.update_light_proj.weight" in own
    return modules, base_keys

