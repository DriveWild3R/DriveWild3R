"""Sky segmentation for the sampler.

The compact head was trained with a sampler that gives sky pixels a reduced share of the Gaussian budget. The
transient-mask head predicts transients only, so sky comes from an off-the-shelf Cityscapes segmenter
(SegFormer-B2, downloaded from the Hugging Face hub on first use).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

MODEL = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
SKY_ID = 10                          # Cityscapes trainId
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class SkySegmenter:
    def __init__(self, device, model: str = MODEL):
        try:
            from transformers import SegformerForSemanticSegmentation
        except ImportError as e:
            raise ImportError("sky segmentation needs the `transformers` package (pip install transformers), "
                              "or run with sky='none' / --sky none") from e
        self.device = device
        self.model = SegformerForSemanticSegmentation.from_pretrained(model).to(device).eval()

    @torch.no_grad()
    def __call__(self, images: torch.Tensor, batch: int = 4, work_size: int = 1024) -> np.ndarray:
        """images [N,3,H,W] in [0,1] -> bool [N,H,W], True = sky."""
        mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        H, W = images.shape[-2:]
        out = []
        for i in range(0, len(images), batch):
            x = images[i:i + batch].to(self.device)
            x = F.interpolate(x, size=(work_size, work_size), mode="bilinear", align_corners=False)
            logits = self.model(pixel_values=(x - mean) / std).logits
            logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
            out.append((logits.argmax(1) == SKY_ID).cpu().numpy())
        return np.concatenate(out)
