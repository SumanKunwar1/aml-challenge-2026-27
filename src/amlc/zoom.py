"""Two-stage coarse-to-fine matching: crop both images around the object, re-extract, re-match.

Why: the PCK tolerance is 10% of the target object's size. At ~32 patches per image side a small
object spans only a few patches, so the tolerance is below one patch and full-image features
cannot resolve it. Cropping to the object multiplies the patches on the object.

Where the object is, without any bounding-box labels:
  * source: the bounding box of all annotated source points of the pair (queries + context points),
  * target: the bounding box of the coarse matches of those same points (outliers removed).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .matcher import match_points


def robust_points(xy: np.ndarray, k: float = 2.5) -> np.ndarray:
    """Drop points far from the median (coarse-match outliers): distance > k * median distance."""
    if len(xy) < 4:
        return xy
    d = np.linalg.norm(xy - np.median(xy, axis=0), axis=1)
    keep = d <= k * max(np.median(d), 1e-6)
    return xy[keep] if keep.sum() >= 2 else xy


def crop_box(xy: np.ndarray, size: tuple[int, int], margin: float, min_frac: float) -> tuple[int, int, int, int]:
    """Box around points, padded by `margin` x its longer side on every side, at least
    `min_frac` x the image's longer side, clipped to the image. Returns (x0, y0, x1, y1)."""
    W, H = size
    (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0)
    half_w = max((x1 - x0) / 2 + margin * side, min_frac * max(W, H) / 2)
    half_h = max((y1 - y0) / 2 + margin * side, min_frac * max(W, H) / 2)
    bx0, bx1 = max(0, int(np.floor(cx - half_w))), min(W, int(np.ceil(cx + half_w)))
    by0, by1 = max(0, int(np.floor(cy - half_h))), min(H, int(np.ceil(cy + half_h)))
    return bx0, by0, max(bx1, bx0 + 1), max(by1, by0 + 1)


def zoom_match(ext, src_img: Image.Image, tgt_img: Image.Image, src_feat, tgt_feat,
               all_src_xy: np.ndarray, query_xy: np.ndarray, mcfg: dict,
               margin: float = 0.3, min_frac: float = 0.2) -> np.ndarray:
    """Coarse match all source points -> crop both images around the object -> fine match the queries.

    `src_img`/`src_feat` and the xy arrays must be in the same frame (already mirrored if the
    caller flipped the source). Returns [N,2] in original target pixels.
    """
    coarse = match_points(src_feat, tgt_feat, all_src_xy, **mcfg)
    sbox = crop_box(all_src_xy, src_img.size, margin, min_frac)
    tbox = crop_box(robust_points(coarse), tgt_img.size, margin, min_frac)

    src_c = ext(src_img.crop(sbox))
    tgt_c = ext(tgt_img.crop(tbox))
    fine = match_points(src_c, tgt_c, query_xy - np.array(sbox[:2], dtype=np.float64), **mcfg)
    return fine + np.array(tbox[:2], dtype=np.float64)
