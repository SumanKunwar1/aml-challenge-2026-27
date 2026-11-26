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

from amlc.backbone import make_extractor
from amlc.data import find_data_root, image_disjoint_folds, load_image, load_split
from amlc.matcher import alignment_score, match_points
from amlc.zoom import zoom_match
from PIL import Image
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

    ext = make_extractor(cfg["backbone"])
    print(f"backbone={cfg['backbone'].get('name') or [m['name'] for m in cfg['backbone']['ensemble']]} device={ext.device} patch={ext.patch} "
          f"| {df['pair_id'].nunique()} pairs, {len(df)} queries")

    mcfg = dict(cfg["matcher"])
    adaptive_flip = bool(mcfg.pop("adaptive_flip", False))
    zcfg = cfg.get("zoom") or {}
    cache: dict = {}  # images recur across pairs; extract each once

    def feats(rel, flip=False):
        if (rel, flip) not in cache:
            cache[rel, flip] = ext(load_image(root, rel), flip=flip)
        return cache[rel, flip]

    t0 = time.time()
    preds = np.zeros((len(df), 2))
    flipped = np.zeros(len(df), dtype=bool)
    for _, g in tqdm(df.groupby("pair_id", sort=False), desc="pairs"):
        src_rel = g["source_image"].iloc[0]
        src, tgt = feats(src_rel), feats(g["target_image"].iloc[0])
        xy = g[["source_x", "source_y"]].to_numpy().astype(np.float64)
        all_xy = g["all_source_xy"].iloc[0].copy()
        flip = False
        if adaptive_flip:
            # "Telling Left from Right": if the mirrored source matches the target better overall,
            # the objects face opposite ways -> match from the mirrored source instead.
            src_m = feats(src_rel, flip=True)
            if alignment_score(src_m, tgt) > alignment_score(src, tgt):
                flip, src = True, src_m
                W = src.orig_size[0]
                xy[:, 0], all_xy[:, 0] = W - xy[:, 0], W - all_xy[:, 0]
                flipped[g.index] = True
        if zcfg.get("enabled"):
            s_img = load_image(root, src_rel)
            if flip:
                s_img = s_img.transpose(Image.FLIP_LEFT_RIGHT)
            preds[g.index] = zoom_match(ext, s_img, load_image(root, g["target_image"].iloc[0]), src, tgt,
                                        all_xy, xy, mcfg, margin=zcfg.get("margin", 0.3),
                                        min_frac=zcfg.get("min_frac", 0.2))
        else:
            preds[g.index] = match_points(src, tgt, xy, **mcfg)
    print(f"done in {time.time() - t0:.1f}s" + (f" | flipped {flipped.mean():.1%} of queries" if adaptive_flip else ""))

    df[["pred_x", "pred_y"]] = preds
    df["flipped"] = flipped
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
        df.drop(columns=["targets", "all_source_xy"]).to_csv(Path(run) / "val_details.csv", index=False)
    else:
        sub_path = Path(run) / "submission.csv"
        write_submission(df["id"], preds, sub_path)
        validate_submission(sub_path, root / "sample_submission.csv", df)
        print(f"submission written and validated: {sub_path}")


if __name__ == "__main__":
    main()
