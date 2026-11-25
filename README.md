# AML Challenge 2026/27 — Semantic Correspondence

Kaggle: https://www.kaggle.com/competitions/aml-challenge-2026-27

## The task in one paragraph
Given a **source image, a target image and a point on the source**, predict **one (x, y)** in the target
image on the semantically corresponding part (nose → nose, wheel → any wheel). Data is a subset of SOCO.
Some queries accept **several** target points (e.g. any wheel of a bus); landing near any of them counts.

## Metric — PCK@0.10
`e(q) = min_t ||ŷ − t|| / L(q)`, correct iff `e(q) < 0.10` (strict). `L` = longest side of the target
object's bounding box (given as `scale` in train.csv only). Score = mean over all queries, each equal weight.
Implemented exactly in [src/amlc/metrics.py](src/amlc/metrics.py) and unit-tested.

## Data facts (from the data page)
| | images | pairs | query rows | source points in JSON |
|---|---|---|---|---|
| train | 517 | 392 | 2,495 | 3,410 |
| test | 129 | 98 | 577 | 898 |

- **Train and test share no images**, so the validation split must be image-disjoint too.
  `image_disjoint_folds` groups images that appear together in a pair into connected components and
  assigns whole components to folds.
- Coordinates are in **original pixels**, origin top-left, `[x, y]`; sizes are `[width, height]`; images vary in size.
- `source_xy[query_index] == (source_x, source_y)` is checked when the data is loaded. Extra JSON source points
  have no CC target and serve as context only. Use `query_index`, not CSV row order.
- `target_points` is a JSON string of `[[x, y], ...]` alternatives, not a box.

## Submission
CSV `id,prediction` with 577 rows; `prediction` = `"[x,y]"` in original target pixels.
`scripts/predict.py --split test` writes it **and validates** ids/row count/format against `sample_submission.csv`.

## Rules — hard constraints (breaking them means disqualification)
1. **No hardcoding.** No manual test labels, no lookups by query id, filename or image fingerprint. Every test
   prediction must come from running the method.
2. **Only the provided data.** No extra SOCO data, no original test annotations, no external datasets.
   **Pretrained models are allowed** (DINOv2/v3, CLIP, SD, …).
3. No hand-labelling of test data; no private code sharing outside the team. Data stays out of git (`.gitignore`).

## Setup (already done on this machine)
```powershell
# Python 3.12 venv managed by uv (CPU-only torch on this laptop: i3, 8 GB RAM, no CUDA)
.venv\Scripts\activate
python -m pytest -q                      # 4 tests: metric, folds, matcher geometry, submission
```
Recreate from scratch: `python -m uv venv --python 3.12 .venv`, then
`python -m uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu`, then `python -m uv pip install -e .`
(exact versions are pinned in `requirements.lock.txt`).

### Getting the data (one-time, needs you)
1. Join the competition on Kaggle and accept the rules.
2. Kaggle → Settings → API → *Generate New Token*; save it as `%USERPROFILE%\.kaggle\access_token`.
3. `powershell -File scripts\download_data.ps1`. It extracts to `data\raw\` and checks the image counts.

## Workflow
```powershell
python scripts/predict.py --split train --limit 30   # smoke test (~2 min CPU)
python scripts/predict.py --split train              # full CV: PCK@0.10 + per-fold spread
python scripts/predict.py --split test               # outputs/<run>/submission.csv (validated)
```
Each run gets its own `outputs/<timestamp>-<config>-<split>/` folder containing a config snapshot, predictions and
per-query errors (`val_details.csv`) for error analysis. To run an experiment, copy `configs/baseline.yaml` and change
one setting at a time.

## Compute plan
- **Laptop (CPU):** development, frozen-feature experiments with ViT-S/B. About 2 s/image at 448 px, and the test set is
  only 129 images, so zero-shot test inference runs fine locally.
- **Kaggle notebook (free T4/P100 GPU, 30 h/week):** large backbones, high resolution, any fine-tuning.
  Upload `src/` + `configs/` as a private Kaggle Dataset (private means rule-compliant), `pip install -e`, and run the same script.

## Roadmap (ordered by expected gain per hour)
1. **Baseline CV number**: DINOv2-B, NN + soft-argmax (`configs/baseline.yaml`).
2. **Backbone/resolution sweep**: dinov2-large, DINOv3 ViT-B/L (gated on Hugging Face: accept the license and run `hf auth login`),
   long side 448 → 644/840, intermediate layers.
3. **Test-time tricks**: horizontal-flip feature averaging, multi-scale fusion, mutual-NN / foreground masking to
   suppress look-alike background.
4. **Repeated parts / left-right confusion**: use the other source points in `source_xy` as geometric context
   (consistency of the whole keypoint set) to break ties between symmetric candidates.
5. **Learned adapter on frozen features** (GPU): small conv/MLP head trained on the train pairs with a
   soft-argmax or contrastive loss, validated with image-disjoint folds.
6. Feature fusion (e.g. DINO + Stable Diffusion features), which is known to help semantic correspondence. Heavy; GPU only.
