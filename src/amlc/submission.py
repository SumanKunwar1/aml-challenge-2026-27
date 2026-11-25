"""Writing and validating the Kaggle submission file (id, prediction="[x,y]")."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def write_submission(ids, preds: np.ndarray, path: str | Path) -> pd.DataFrame:
    preds = np.asarray(preds, dtype=np.float64).reshape(-1, 2)
    sub = pd.DataFrame({
        "id": list(ids),
        "prediction": [json.dumps([round(float(x), 2), round(float(y), 2)]) for x, y in preds],
    })
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    return sub


def validate_submission(path: str | Path, sample_path: str | Path, test_df: pd.DataFrame | None = None) -> None:
    """Raise if the file would be rejected or is obviously wrong."""
    sub, sample = pd.read_csv(path), pd.read_csv(sample_path)
    assert list(sub.columns) == ["id", "prediction"], f"columns must be id,prediction, got {list(sub.columns)}"
    assert len(sub) == len(sample), f"expected {len(sample)} rows, got {len(sub)}"
    assert sub["id"].is_unique, "duplicate ids"
    assert set(sub["id"]) == set(sample["id"]), "ids differ from sample_submission.csv"
    pts = np.array([json.loads(p) for p in sub["prediction"]], dtype=np.float64)
    assert pts.shape == (len(sub), 2) and np.isfinite(pts).all(), "predictions must be finite [x,y]"
    if test_df is not None:  # warn (not fail) on points outside the target image
        size = sub["id"].map(dict(zip(test_df["id"], test_df["target_size"])))
        W, H = np.array([s[0] for s in size]), np.array([s[1] for s in size])
        out = (pts[:, 0] < 0) | (pts[:, 1] < 0) | (pts[:, 0] > W) | (pts[:, 1] > H)
        if out.any():
            print(f"WARNING: {out.sum()} predictions fall outside their target image")
