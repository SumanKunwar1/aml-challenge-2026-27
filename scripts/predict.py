"""Run the matcher on train (local validation, PCK@0.10) or test (Kaggle submission).

Examples (from the project root):
  python scripts/predict.py --split train --limit 200        # quick validation smoke test
  python scripts/predict.py --split train                     # full validation, per-fold PCK
  python scripts/predict.py --split test                      # writes outputs/<run>/submission.csv
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from amlc.backbone import DinoExtractor
from amlc.data import find_data_root, image_disjoint_folds, load_image, load_split
from amlc.matcher import match_points
from amlc.metrics import normalized_errors
from amlc.submission import validate_submission, write_submission


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--limit", type=int, default=0, help="only the first N pairs (debugging)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    root = find_data_root(args.data)
    df = load_split(root, args.split)
    if args.limit:
        keep = df["pair_id"].drop_duplicates().iloc[: args.limit]
        df = df[df["pair_id"].isin(keep)].reset_index(drop=True)

    run = args.out or f"outputs/{datetime.now():%Y%m%d-%H%M%S}-{Path(args.config).stem}-{args.split}"
    Path(run).mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(Path(run) / "config.yaml", "w"))

    ext = DinoExtractor(**cfg["backbone"])
    print(f"backbone={cfg['backbone']['name']} device={ext.device} patch={ext.patch} "
          f"| {df['pair_id'].nunique()} pairs, {len(df)} queries")

    cache: dict = {}  # images recur across pairs; extract each once

    def feats(rel):
        if rel not in cache:
            cache[rel] = ext(load_image(root, rel))
        return cache[rel]

    t0 = time.time()
    preds = np.zeros((len(df), 2))
    for _, g in tqdm(df.groupby("pair_id", sort=False), desc="pairs"):
        src, tgt = feats(g["source_image"].iloc[0]), feats(g["target_image"].iloc[0])
        preds[g.index] = match_points(src, tgt, g[["source_x", "source_y"]].to_numpy(), **cfg["matcher"])
    print(f"done in {time.time() - t0:.1f}s")

    df[["pred_x", "pred_y"]] = preds
    df[["id", "pred_x", "pred_y"]].rename(columns={"pred_x": "x", "pred_y": "y"}).to_csv(Path(run) / "predictions.csv", index=False)

    if args.split == "train":
        alpha = cfg["eval"]["alpha"]
        df["err"] = normalized_errors(preds, df["targets"].tolist(), df["scale"].to_numpy())
        df["fold"] = image_disjoint_folds(df, cfg["eval"]["n_folds"])
        per_fold = df.groupby("fold")["err"].apply(lambda e: (e < alpha).mean())
        print(f"PCK@{alpha}: {(df['err'] < alpha).mean():.4f}  "
              f"(folds: {', '.join(f'{v:.3f}' for v in per_fold)}; std {per_fold.std():.3f})")
        for a in (0.05, 0.15):
            print(f"  PCK@{a}: {(df['err'] < a).mean():.4f}")
        df.drop(columns=["targets"]).to_csv(Path(run) / "val_details.csv", index=False)
    else:
        sub_path = Path(run) / "submission.csv"
        write_submission(df["id"], preds, sub_path)
        validate_submission(sub_path, root / "sample_submission.csv", df)
        print(f"submission written and validated: {sub_path}")


if __name__ == "__main__":
    main()
