"""Loading the competition files and building leak-free validation folds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def find_data_root(start: str | Path = "data/raw") -> Path:
    """Return the directory that contains train.csv (handles nested zip extraction)."""
    start = Path(start)
    if (start / "train.csv").exists():
        return start
    hits = sorted(start.rglob("train.csv"))
    if not hits:
        raise FileNotFoundError(
            f"train.csv not found under {start.resolve()}. Run scripts/download_data.ps1 first."
        )
    return hits[0].parent


def load_split(root: str | Path, split: str) -> pd.DataFrame:
    """Load `train` or `test` queries, joined with pair metadata (image sizes).

    Adds parsed columns: `targets` (np.ndarray [K,2], train only),
    `source_size`/`target_size` as (W, H) tuples.
    """
    root = Path(root)
    df = pd.read_csv(root / f"{split}.csv")
    with open(root / f"{split}_pairs.json", encoding="utf-8") as f:
        pairs = {p["pair_id"]: p for p in json.load(f)["pairs"]}

    df["source_size"] = df["pair_id"].map(lambda k: tuple(pairs[k]["source_size"]))
    df["target_size"] = df["pair_id"].map(lambda k: tuple(pairs[k]["target_size"]))
    if "target_points" in df.columns:
        df["targets"] = df["target_points"].map(lambda s: np.asarray(json.loads(s), dtype=np.float64).reshape(-1, 2))

    # Integrity check stated in the data spec: source_xy[query_index] == (source_x, source_y)
    sxy = np.array([pairs[p]["source_xy"][q] for p, q in zip(df["pair_id"], df["query_index"])], dtype=np.float64)
    if not np.allclose(sxy, df[["source_x", "source_y"]].to_numpy(), atol=1e-3):
        raise ValueError(f"{split}: source_xy / CSV source point mismatch")
    # All annotated source points of the pair (queries + context points): they outline the source object.
    df["all_source_xy"] = df["pair_id"].map(lambda k: np.asarray(pairs[k]["source_xy"], dtype=np.float64).reshape(-1, 2))
    return df


def image_disjoint_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Assign each row a fold so that no image appears in two folds.

    Train and test share no images, so validation must not either: images that co-occur in
    any pair are merged into one connected component, and whole components go to a fold
    (greedy balancing by query count).
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s, t in zip(df["source_image"], df["target_image"]):
        parent[find(s)] = find(t)

    comp = df["source_image"].map(find)
    sizes = comp.value_counts()
    rng = np.random.default_rng(seed)
    order = rng.permutation(sizes.index.to_numpy())
    order = sorted(order, key=lambda c: -sizes[c])  # stable: largest first, ties shuffled
    load = np.zeros(n_folds)
    comp_fold = {}
    for c in order:
        k = int(load.argmin())
        comp_fold[c] = k
        load[k] += sizes[c]
    return comp.map(comp_fold).to_numpy()


def load_image(root: str | Path, rel_path: str) -> Image.Image:
    return Image.open(Path(root) / rel_path).convert("RGB")
