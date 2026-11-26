"""Frozen ViT dense-feature extractor (DINOv2 / DINOv3 via Hugging Face transformers).

Coordinate convention: an image of original size (W, H) is resized to (W', H') = (w*p, h*p),
where p is the patch size and (w, h) the token grid. Pixel x maps to x' = x * W'/W.
Patch j covers [j*p, (j+1)*p), so its centre in original pixels is (j + 0.5) * p * W / W'.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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


WEIGHT_ROOTS = ("data/models", "/kaggle/input")


def find_weights_dir(dirname: str) -> str | None:
    """Locate a local copy of model weights: a folder called `dirname` holding config.json, under
    data/models (laptop) or /kaggle/input (private Kaggle dataset; mount layout varies)."""
    for root in map(Path, WEIGHT_ROOTS):
        if not root.exists():
            continue
        if (root / dirname / "config.json").exists():
            return str(root / dirname)
        for cfg in root.rglob("config.json"):  # e.g. /kaggle/input/amlc-dinov3-vitl16/config.json
            if dirname in cfg.parent.as_posix():
                return str(cfg.parent)
    return None


class DinoExtractor:
    def __init__(self, name: str = "facebook/dinov2-base", long_side: int = 448,
                 layer: int = -1, layers: list[int] | None = None, device: str | None = None,
                 weights_dir: str | None = None):
        """`layer`: one block (-1 = final, layer-normed output). `layers`: several hidden-state
        indices whose L2-normalised features are concatenated (overrides `layer`).
        `weights_dir`: load from a local folder of that name if one exists (gated models on Kaggle,
        where API-launched runs cannot read secrets), otherwise download `name` from the Hub."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        src = find_weights_dir(weights_dir) if weights_dir else None
        print(f"loading backbone from {src or name}", flush=True)
        self.model = AutoModel.from_pretrained(src or name).eval().to(self.device)
        cfg = self.model.config
        self.patch = int(cfg.patch_size)
        self.n_prefix = 1 + int(getattr(cfg, "num_register_tokens", 0) or 0)  # CLS + registers
        self.long_side = long_side
        self.layer = layer
        self.layers = list(layers) if layers else None

    def _resize_dims(self, W: int, H: int) -> tuple[int, int]:
        s = self.long_side / max(W, H)
        p = self.patch
        return max(p, round(W * s / p) * p), max(p, round(H * s / p) * p)

    @torch.inference_mode()
    def __call__(self, img: Image.Image, flip: bool = False) -> FeatureMap:
        """Dense features. With flip=True the image is mirrored first, so the returned map lives
        in mirrored coordinates (x_mirror = W - x)."""
        if flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        W, H = img.size
        Wr, Hr = self._resize_dims(W, H)
        x = torch.from_numpy(np.asarray(img.resize((Wr, Hr), Image.BICUBIC), dtype=np.float32) / 255.0)
        x = (x - torch.tensor(IMAGENET_MEAN)) / torch.tensor(IMAGENET_STD)
        x = x.permute(2, 0, 1)[None].to(self.device)
        h, w = Hr // self.patch, Wr // self.patch

        def grid(tokens: torch.Tensor) -> torch.Tensor:
            f = tokens[0, self.n_prefix:].reshape(h, w, -1).permute(2, 0, 1).float()
            return F.normalize(f, dim=0)

        if self.layers:
            hs = self.model(pixel_values=x, output_hidden_states=True).hidden_states
            f = F.normalize(torch.cat([grid(hs[i]) for i in self.layers], dim=0), dim=0)
        elif self.layer == -1:
            f = grid(self.model(pixel_values=x).last_hidden_state)
        else:
            f = grid(self.model(pixel_values=x, output_hidden_states=True).hidden_states[self.layer])
        return FeatureMap(f.cpu(), (W, H), self.patch)


class MultiExtractor:
    """Ensemble of backbones: each model's features are resampled to the grid of the first one,
    scaled by sqrt(weight), concatenated and re-normalised. A dot product of these descriptors is
    the weighted average of the individual models' cosine similarities."""

    def __init__(self, members: list[dict], weights: list[float] | None = None, device: str | None = None):
        self.exts = [DinoExtractor(**m, device=device) for m in members]
        w = weights or [1.0] * len(self.exts)
        self.scales = [float(x) ** 0.5 / sum(w) ** 0.5 for x in w]
        self.device = self.exts[0].device
        self.patch = self.exts[0].patch

    def __call__(self, img: Image.Image, flip: bool = False) -> FeatureMap:
        maps = [e(img, flip=flip) for e in self.exts]
        h, w = maps[0].feats.shape[1:]
        parts = []
        for m, s in zip(maps, self.scales):
            f = m.feats
            if f.shape[1:] != (h, w):
                f = F.normalize(F.interpolate(f[None], size=(h, w), mode="bilinear", align_corners=False)[0], dim=0)
            parts.append(f * s)
        return FeatureMap(torch.cat(parts, dim=0), maps[0].orig_size, self.patch)


def make_extractor(bcfg: dict):
    """`backbone:` config -> extractor. Either a single model's kwargs, or
    {ensemble: [ {name: ..., long_side: ...}, ... ], weights: [...]}."""
    if "ensemble" in bcfg:
        return MultiExtractor(bcfg["ensemble"], bcfg.get("weights"))
    return DinoExtractor(**bcfg)
