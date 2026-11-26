"""Point matching on dense feature maps."""
from __future__ import annotations

import numpy as np
import torch

from .backbone import FeatureMap


def alignment_score(src: FeatureMap, tgt: FeatureMap) -> float:
    """How well two images match overall: mean over source patches of the best cosine similarity
    in the target. Used to decide whether the mirrored source matches the target better."""
    C = src.feats.shape[0]
    a, b = src.feats.reshape(C, -1), tgt.feats.reshape(C, -1)
    return float((a.T @ b).max(dim=1).values.mean())


def match_points(src: FeatureMap, tgt: FeatureMap, src_xy: np.ndarray,
                 radius: int = 2, temperature: float = 0.04) -> np.ndarray:
    """For each source point, find the most similar target location.

    Cosine nearest neighbour over the target grid, refined by a soft-argmax inside a
    (2r+1)x(2r+1) window around the peak for sub-patch precision. Returns [N,2] in
    original target-image pixels.
    """
    q = src.sample(src_xy)                                  # [N, C]
    C, h, w = tgt.feats.shape
    sim = q @ tgt.feats.reshape(C, -1)                      # [N, h*w]
    best = sim.argmax(dim=1)
    by, bx = (best // w).numpy(), (best % w).numpy()
    gx, gy = bx.astype(np.float64), by.astype(np.float64)

    if radius > 0:
        sim = sim.view(-1, h, w)
        for i in range(len(q)):
            y0, y1 = max(0, by[i] - radius), min(h, by[i] + radius + 1)
            x0, x1 = max(0, bx[i] - radius), min(w, bx[i] + radius + 1)
            win = sim[i, y0:y1, x0:x1]
            wts = torch.softmax(win.flatten() / temperature, 0).view_as(win)
            ys, xs = torch.meshgrid(torch.arange(y0, y1), torch.arange(x0, x1), indexing="ij")
            gx[i] = float((wts * xs).sum())
            gy[i] = float((wts * ys).sum())

    return tgt.to_original(gx, gy)
