import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from amlc.backbone import FeatureMap
from amlc.data import image_disjoint_folds
from amlc.matcher import match_points
from amlc.metrics import normalized_errors, pck
from amlc.submission import validate_submission, write_submission


def test_pck_uses_nearest_target_and_strict_threshold():
    preds = np.array([[0, 0], [100, 0], [0, 0]])
    targets = [np.array([[50, 0], [5, 0]]), np.array([[120, 0]]), np.array([[10, 0]])]
    scales = np.array([100.0, 200.0, 100.0])
    np.testing.assert_allclose(normalized_errors(preds, targets, scales), [0.05, 0.10, 0.10])
    assert pck(preds, targets, scales) == 1 / 3  # exactly 0.10 is NOT correct (e < 0.10)


def test_folds_are_image_disjoint():
    df = pd.DataFrame({
        "source_image": ["a", "b", "c", "e", "g", "h"],
        "target_image": ["b", "c", "d", "f", "h", "i"],
    })
    folds = image_disjoint_folds(df, n_folds=3)
    img_fold = {}
    for s, t, k in zip(df["source_image"], df["target_image"], folds):
        for im in (s, t):
            assert img_fold.setdefault(im, k) == k


def test_matcher_recovers_identity_mapping():
    torch.manual_seed(0)
    f = F.normalize(torch.randn(64, 12, 16), dim=0)
    src = FeatureMap(f, (320, 240), 14)       # different original sizes, same grid
    tgt = FeatureMap(f.clone(), (640, 480), 14)
    xy = np.array([[50.0, 30.0], [300.0, 200.0]])
    pred = match_points(src, tgt, xy, radius=0)
    # identical features -> same relative position, up to half a patch of quantisation
    cell = np.array([640 / 16, 480 / 12])
    assert np.all(np.abs(pred - xy * 2) <= cell / 2 + 1e-6)


def test_submission_roundtrip(tmp_path):
    sample = pd.DataFrame({"id": ["q1", "q2"], "prediction": ["[1.0,1.0]", "[2.0,2.0]"]})
    sample.to_csv(tmp_path / "sample.csv", index=False)
    write_submission(["q2", "q1"], np.array([[3.5, 4.25], [1, 2]]), tmp_path / "sub.csv")
    validate_submission(tmp_path / "sub.csv", tmp_path / "sample.csv")
    assert json.loads(pd.read_csv(tmp_path / "sub.csv")["prediction"][0]) == [3.5, 4.25]


def test_crop_box_contains_points_and_respects_bounds():
    from amlc.zoom import crop_box, robust_points
    xy = np.array([[100.0, 50.0], [200.0, 120.0], [150.0, 90.0]])
    x0, y0, x1, y1 = crop_box(xy, (640, 480), margin=0.3, min_frac=0.2)
    assert 0 <= x0 <= 100 and 0 <= y0 <= 50 and 200 <= x1 <= 640 and 120 <= y1 <= 480
    # padding = 0.3 * longer side (100) on each side
    assert (x0, x1) == (70, 230)
    # tiny cluster still gets at least min_frac * long side
    x0, y0, x1, y1 = crop_box(np.array([[320.0, 240.0], [321.0, 241.0]]), (640, 480), 0.3, 0.2)
    assert x1 - x0 >= 127 and y1 - y0 >= 127
    # an outlier coarse match is dropped
    pts = np.array([[10.0, 10], [12, 11], [11, 13], [13, 12], [500, 400]])
    assert len(robust_points(pts)) == 4
