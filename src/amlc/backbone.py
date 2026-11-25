"""Frozen ViT dense-feature extractor (DINOv2 / DINOv3 via Hugging Face transformers).

Coordinate convention: an image of original size (W, H) is resized to (W', H') = (w*p, h*p),
where p is the patch size and (w, h) the token grid. Pixel x maps to x' = x * W'/W.
Patch j covers [j*p, (j+1)*p), so its centre in original pixels is (j + 0.5) * p * W / W'.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class FeatureMap:
    feats: torch.Tensor          # [C, h, w], L2-normalised along C
    orig_size: tuple[int, int]   # (W, H) of the original image
    patch: int

    @property
    def grid(self) -> tuple[int, int]:
        return self.feats.shape[2], self.feats.shape[1]  # (w, h)

    def to_original(self, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
        """Continuous grid coordinates (patch units, centre of patch j = j) -> original pixels."""
        w, h = self.grid
        W, H = self.orig_size
        return np.stack([(gx + 0.5) * W / w, (gy + 0.5) * H / h], axis=-1)

    def sample(self, xy: np.ndarray) -> torch.Tensor:
        """Bilinearly sample descriptors at original-pixel points xy [N,2] -> [N, C]."""
        W, H = self.orig_size
        xy = torch.as_tensor(np.asarray(xy, dtype=np.float32)).reshape(-1, 2)
        # align_corners=False: -1/+1 are the outer image edges, consistent with the convention above
        grid = torch.stack([2 * xy[:, 0] / W - 1, 2 * xy[:, 1] / H - 1], dim=-1).view(1, -1, 1, 2)
        d = F.grid_sample(self.feats[None], grid.to(self.feats), mode="bilinear", align_corners=False)
        return F.normalize(d[0, :, :, 0].T, dim=-1)


class DinoExtractor:
    def __init__(self, name: str = "facebook/dinov2-base", long_side: int = 448,
                 layer: int = -1, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(name).eval().to(self.device)
        cfg = self.model.config
        self.patch = int(cfg.patch_size)
        self.n_prefix = 1 + int(getattr(cfg, "num_register_tokens", 0) or 0)  # CLS + registers
        self.long_side = long_side
        self.layer = layer

    def _resize_dims(self, W: int, H: int) -> tuple[int, int]:
        s = self.long_side / max(W, H)
        p = self.patch
        return max(p, round(W * s / p) * p), max(p, round(H * s / p) * p)

    @torch.inference_mode()
    def __call__(self, img: Image.Image) -> FeatureMap:
        W, H = img.size
        Wr, Hr = self._resize_dims(W, H)
        x = torch.from_numpy(np.asarray(img.resize((Wr, Hr), Image.BICUBIC), dtype=np.float32) / 255.0)
        x = (x - torch.tensor(IMAGENET_MEAN)) / torch.tensor(IMAGENET_STD)
        x = x.permute(2, 0, 1)[None].to(self.device)
        if self.layer == -1:
            tokens = self.model(pixel_values=x).last_hidden_state
        else:
            tokens = self.model(pixel_values=x, output_hidden_states=True).hidden_states[self.layer]
        h, w = Hr // self.patch, Wr // self.patch
        f = tokens[0, self.n_prefix:].reshape(h, w, -1).permute(2, 0, 1).float()
        return FeatureMap(F.normalize(f, dim=0).cpu(), (W, H), self.patch)
