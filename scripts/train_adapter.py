"""Train a light adapter on frozen backbone features, evaluate it with image-disjoint CV,
then retrain on all training pairs and write a test submission -- all in one run.

Pipeline per pair (same as configs/zoom.yaml at test time):
  1. coarse: raw features on full images, match all source points -> target object box
  2. crop source (box of all source points) and target (box of coarse matches)
  3. fine: features of both crops -> ADAPTER -> match the queries (argmax + soft-argmax)

The adapter is residual with a zero-initialised last layer, so before training it reproduces the
zero-shot zoom pipeline exactly; training can only move away from that if it helps on held-out folds.

Loss: for each query, softmax over all target-crop cells of cos(src_q, tgt_cell)/tau, cross-entropy
against a soft label that puts Gaussian mass around EVERY accepted target (any of them counts in PCK).

  python scripts/train_adapter.py --config configs/adapter.yaml               # CV + final + test
  python scripts/train_adapter.py --config configs/adapter_smoke.yaml --limit 20   # CPU smoke test
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from amlc.backbone import FeatureMap, make_extractor
from amlc.data import find_data_root, image_disjoint_folds, load_image, load_split
from amlc.matcher import match_points
from amlc.metrics import normalized_errors
from amlc.submission import validate_submission, write_submission
from amlc.zoom import crop_box, robust_points


# --------------------------------------------------------------------------- model
class Adapter(nn.Module):
    def __init__(self, c: int, hidden: int = 256, tau: float = 0.04):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden, c, 1),
        )
        nn.init.zeros_(self.block[-1].weight)
        nn.init.zeros_(self.block[-1].bias)
        self.log_tau = nn.Parameter(torch.tensor(float(np.log(tau))))

    def forward(self, f: torch.Tensor) -> torch.Tensor:  # [C,h,w] -> [C,h,w], unit norm along C
        return F.normalize(f + self.block(f[None])[0], dim=0)


def sample(feats: torch.Tensor, xy: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinear sample [C,h,w] at pixel coords xy [N,2] of an image of `size`=(W,H) -> [N,C]."""
    W, H = size
    g = torch.stack([2 * xy[:, 0] / W - 1, 2 * xy[:, 1] / H - 1], -1).view(1, -1, 1, 2)
    return F.normalize(F.grid_sample(feats[None], g, mode="bilinear", align_corners=False)[0, :, :, 0].T, dim=-1)


# --------------------------------------------------------------------------- data
def build_items(df, root, ext, mcfg, zcfg, desc):
    """Per pair: crop boxes + fp16 crop features + queries/targets in crop coordinates."""
    cache = {}

    def full(rel):
        if rel not in cache:
            cache[rel] = ext(load_image(root, rel))
        return cache[rel]

    items = []
    for pid, g in tqdm(df.groupby("pair_id", sort=False), desc=desc):
        s_rel, t_rel = g["source_image"].iloc[0], g["target_image"].iloc[0]
        s_img, t_img = load_image(root, s_rel), load_image(root, t_rel)
        all_xy = g["all_source_xy"].iloc[0]
        coarse = match_points(full(s_rel), full(t_rel), all_xy, **mcfg)
        sbox = crop_box(all_xy, s_img.size, zcfg["margin"], zcfg["min_frac"])
        tbox = crop_box(robust_points(coarse), t_img.size, zcfg["margin"], zcfg["min_frac"])
        sf, tf = ext(s_img.crop(sbox)), ext(t_img.crop(tbox))
        so, to = np.array(sbox[:2], dtype=np.float64), np.array(tbox[:2], dtype=np.float64)
        it = dict(pair_id=pid, rows=g.index.to_numpy(), tbox_off=to,
                  s_feats=sf.feats.half(), s_size=sf.orig_size, t_feats=tf.feats.half(), t_size=tf.orig_size,
                  patch=tf.patch, q=g[["source_x", "source_y"]].to_numpy() - so)
        if "targets" in g:
            it["targets"] = [t - to for t in g["targets"]]
            it["scale"] = g["scale"].to_numpy()
        items.append(it)
    return items


def soft_labels(it, sigma_frac: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, h*w] target distributions (Gaussians around every accepted target) and a validity mask."""
    C, h, w = it["t_feats"].shape
    W, H = it["t_size"]
    cx = (torch.arange(w, device=device) + 0.5) * W / w
    cy = (torch.arange(h, device=device) + 0.5) * H / h
    cells = torch.stack(torch.meshgrid(cy, cx, indexing="ij"), -1).reshape(-1, 2).flip(-1)  # [hw,2] (x,y)
    cell = max(W / w, H / h)
    labels, valid = [], []
    for tg, sc in zip(it["targets"], it["scale"]):
        t = torch.as_tensor(tg, dtype=torch.float32, device=device)
        d2 = torch.cdist(cells, t).pow(2).min(dim=1).values
        sigma = max(sigma_frac * float(sc), 0.5 * cell)
        p = torch.exp(-d2 / (2 * sigma ** 2))
        valid.append(bool(p.max() > 1e-3))  # target fell outside the crop -> nothing to learn
        labels.append(p / p.sum().clamp_min(1e-12))
    return torch.stack(labels), torch.tensor(valid, device=device)


# --------------------------------------------------------------------------- train / eval
def train(items, cfg, device, log_every=0, epochs=None, val_items=None, n_rows=0, eval_every=0):
    """Train an adapter. With val_items, also returns {epoch: predictions on val rows} every
    `eval_every` epochs (epoch 0 = zero-shot), so CV can pick the number of epochs."""
    acfg = dict(cfg["adapter"])
    if epochs is not None:
        acfg["epochs"] = epochs
    snaps = {}
    if val_items is not None:
        snaps[0] = predict(val_items, None, cfg["matcher"], device, n_rows)
    C = items[0]["t_feats"].shape[0]
    model = Adapter(C, acfg["hidden"], cfg["matcher"]["temperature"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=acfg["lr"], weight_decay=acfg["weight_decay"])
    steps = acfg["epochs"] * len(items)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=acfg["lr"], total_steps=steps, pct_start=0.1)
    labels = [soft_labels(it, acfg["sigma_frac"], device) for it in items]
    rng = np.random.default_rng(0)
    for ep in range(acfg["epochs"]):
        model.train()
        tot = 0.0
        for i in rng.permutation(len(items)):
            it, (lab, ok) = items[i], labels[i]
            if not ok.any():
                sched.step()
                continue
            sf = it["s_feats"].to(device).float()
            tf = it["t_feats"].to(device).float()
            if acfg.get("feat_dropout", 0) > 0:
                sf = F.dropout(sf, acfg["feat_dropout"])
                tf = F.dropout(tf, acfg["feat_dropout"])
            sa, ta = model(sf), model(tf)
            q = sample(sa, torch.as_tensor(it["q"], dtype=torch.float32, device=device), it["s_size"])
            logits = q @ ta.reshape(ta.shape[0], -1) / model.log_tau.exp()
            loss = -(lab[ok] * F.log_softmax(logits[ok], dim=1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        if log_every and (ep + 1) % log_every == 0:
            print(f"  epoch {ep + 1}: loss {tot / len(items):.4f}  tau {model.log_tau.exp().item():.4f}", flush=True)
        if val_items is not None and eval_every and (ep + 1) % eval_every == 0:
            snaps[ep + 1] = predict(val_items, model.eval(), cfg["matcher"], device, n_rows)
    model.eval()
    return (model, snaps) if val_items is not None else model


@torch.no_grad()
def predict(items, model, mcfg, device, n_rows):
    preds = np.zeros((n_rows, 2))
    for it in items:
        sf, tf = it["s_feats"].to(device).float(), it["t_feats"].to(device).float()
        if model is not None:
            sf, tf = model(sf), model(tf)
        src = FeatureMap(sf.cpu(), it["s_size"], it["patch"])
        tgt = FeatureMap(tf.cpu(), it["t_size"], it["patch"])
        preds[it["rows"]] = match_points(src, tgt, it["q"], **mcfg) + it["tbox_off"]
    return preds


def pck(df, preds, alpha):
    e = normalized_errors(preds, df["targets"].tolist(), df["scale"].to_numpy())
    return float((e < alpha).mean()), e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/adapter.yaml")
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--limit", type=int, default=0, help="only the first N train/test pairs (debugging)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-cv", action="store_true")
    ap.add_argument("--no-test", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    mcfg, zcfg, alpha = cfg["matcher"], cfg["zoom"], cfg["eval"]["alpha"]
    run = Path(args.out or f"outputs/{datetime.now():%Y%m%d-%H%M%S}-{Path(args.config).stem}")
    run.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(run / "config.yaml", "w"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    root = find_data_root(args.data)
    tr = load_split(root, "train")
    if args.limit:
        keep = tr["pair_id"].drop_duplicates().iloc[: args.limit]
        tr = tr[tr["pair_id"].isin(keep)].reset_index(drop=True)
    ext = make_extractor(cfg["backbone"])
    print(f"backbone={cfg['backbone'].get('name') or [m['name'] for m in cfg['backbone']['ensemble']]} device={ext.device} | train {tr['pair_id'].nunique()} pairs, {len(tr)} queries", flush=True)

    t0 = time.time()
    items = build_items(tr, root, ext, mcfg, zcfg, "train features")
    print(f"features in {time.time() - t0:.0f}s", flush=True)

    zs, _ = pck(tr, predict(items, None, mcfg, device, len(tr)), alpha)
    print(f"zero-shot zoom PCK@{alpha}: {zs:.4f}", flush=True)

    # Cheap sweep of the final refinement step on the cached crop features (zero-shot).
    for r in cfg.get("sweep", {}).get("radius", []):
        for t in cfg.get("sweep", {}).get("temperature", []):
            s, _ = pck(tr, predict(items, None, {"radius": r, "temperature": t}, device, len(tr)), alpha)
            print(f"  sweep radius={r} temperature={t}: zero-shot PCK {s:.4f}", flush=True)

    if not args.no_cv:
        fold_of_row = image_disjoint_folds(tr, cfg["eval"]["n_folds"])
        item_fold = np.array([fold_of_row[it["rows"][0]] for it in items])
        eval_every = cfg["adapter"].get("eval_every", 2)
        by_epoch: dict[int, np.ndarray] = {}
        for k in range(cfg["eval"]["n_folds"]):
            tr_items = [it for it, f in zip(items, item_fold) if f != k]
            va_items = [it for it, f in zip(items, item_fold) if f == k]
            if not va_items or not tr_items:
                continue
            _, snaps = train(tr_items, cfg, device, val_items=va_items, n_rows=len(tr), eval_every=eval_every)
            rows = np.concatenate([it["rows"] for it in va_items])
            for ep, p in snaps.items():  # rows of other folds stay 0 in p
                by_epoch[ep] = by_epoch.get(ep, np.zeros((len(tr), 2))) + p
            last = max(snaps)
            fk, _ = pck(tr.iloc[rows].reset_index(drop=True), snaps[last][rows], alpha)
            print(f"  fold {k}: adapter PCK {fk:.4f} after {last} epochs", flush=True)
        curve = {ep: pck(tr, p, alpha)[0] for ep, p in sorted(by_epoch.items())}
        print("CV PCK by epoch: " + "  ".join(f"{ep}:{v:.4f}" for ep, v in curve.items()), flush=True)
        best_ep = max(curve, key=lambda e: (round(curve[e], 4), -e))
        cv, err = pck(tr, by_epoch[best_ep], alpha)
        preds = by_epoch[best_ep]
        print(f"CV adapter PCK@{alpha}: {cv:.4f} at {best_ep} epochs  (zero-shot zoom {zs:.4f}, delta {cv - zs:+.4f})", flush=True)
        cfg["adapter"]["best_epochs"] = int(best_ep)
        out = tr.drop(columns=["targets", "all_source_xy"]).copy()
        out[["pred_x", "pred_y"]], out["err"] = preds, err
        out.to_csv(run / "val_details.csv", index=False)

    if args.no_test:
        return
    n_ep = cfg["adapter"].get("best_epochs", cfg["adapter"]["epochs"])
    if n_ep == 0:
        print("CV says the adapter does not help -> test predictions use zero-shot zoom", flush=True)
        model = None
    else:
        print(f"training final adapter on all training pairs for {n_ep} epochs", flush=True)
        model = train(items, cfg, device, log_every=max(1, n_ep // 5), epochs=n_ep)
        torch.save(model.state_dict(), run / "adapter.pt")
    del items

    te = load_split(root, "test")
    if args.limit:
        keep = te["pair_id"].drop_duplicates().iloc[: args.limit]
        te = te[te["pair_id"].isin(keep)].reset_index(drop=True)
    te_items = build_items(te, root, ext, mcfg, zcfg, "test features")
    preds = predict(te_items, model, mcfg, device, len(te))
    sub = run / "submission.csv"
    write_submission(te["id"], preds, sub)
    if not args.limit:
        validate_submission(sub, root / "sample_submission.csv", te)
    print(f"submission: {sub}", flush=True)


if __name__ == "__main__":
    main()
