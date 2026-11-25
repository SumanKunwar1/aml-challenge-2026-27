"""Competition metric: PCK@alpha with multiple accepted targets.

e(q) = min_{t in A(q)} ||y_hat(q) - t|| / L(q);  correct iff e(q) < alpha (strict).
L(q) is the longest side of the target object's bounding box (`scale` column in train.csv).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def normalized_errors(
    preds: np.ndarray, targets: Sequence[np.ndarray], scales: np.ndarray
) -> np.ndarray:
    """Per-query distance to the nearest accepted target, divided by the object scale."""
    preds = np.asarray(preds, dtype=np.float64).reshape(-1, 2)
    scales = np.asarray(scales, dtype=np.float64).reshape(-1)
    if not (len(preds) == len(targets) == len(scales)):
        raise ValueError(f"length mismatch: {len(preds)} preds, {len(targets)} targets, {len(scales)} scales")
    errs = np.empty(len(preds))
    for i, (p, t) in enumerate(zip(preds, targets)):
        t = np.asarray(t, dtype=np.float64).reshape(-1, 2)
        errs[i] = np.linalg.norm(t - p, axis=1).min() / scales[i]
    return errs


def pck(preds, targets, scales, alpha: float = 0.10) -> float:
    """Fraction of queries with normalized error strictly below alpha."""
    return float((normalized_errors(preds, targets, scales) < alpha).mean())
