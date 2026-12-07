"""Unit tests for dataset hygiene, metrics, joint thresholds, perturbations, and Grad-CAM."""

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image

from src.common.config import load_pipeline_config
from src.common.datasets import deduplicate_cleanpatrick_df, detect_border_ruler_heuristic
from src.common.explainability import compute_gradcam
from src.common.metrics import (
    clopper_pearson_ci,
    compute_binary_metrics,
    compute_subgroup_fairness,
    patient_clustered_bootstrap_ci,
    search_thresholds_joint,
    verify_disjoint_splits,
)
from src.common.ruler_perturb import apply_ink_circle_probe, apply_synthetic_ruler
from src.common.transforms import get_eval_transform, get_train_transform


def test_pipeline_config_loads() -> None:
    cfg = load_pipeline_config("configs/pipeline.yaml")
    assert cfg["seed"] == 42
    assert cfg["backbone"] == "convnext_tiny"
    assert cfg["track_b_cf_mode"] in {"fastdime_med", "inpaint_fallback"}
    assert "ita_min_spearman_rho" not in cfg


def test_cleanpatrick_dedup_preserves_negative_and_nan_singletons() -> None:
    df = pd.DataFrame(
        [
            {
                "md5hash": "h_neg_b",
                "fitzpatrick": 5,
                "off_topic_sample": 0,
                "label_error": 0,
                "three_partition_label": "malignant",
                "label": "melanoma",
                "nd_clique": -1,
            },
            {
                "md5hash": "h_neg_a",
                "fitzpatrick": 6,
                "off_topic_sample": 0,
                "label_error": 0,
                "three_partition_label": "benign",
                "label": "nevus",
                "nd_clique": -1,
            },
            {
                "md5hash": "h_nan",
                "fitzpatrick": 1,
                "off_topic_sample": 0,
                "label_error": 0,
                "three_partition_label": "benign",
                "label": "nevus",
                "nd_clique": float("nan"),
            },
            {
                "md5hash": "h_c1_z",
                "fitzpatrick": 3,
                "off_topic_sample": 0,
                "label_error": 0,
                "three_partition_label": "malignant",
                "label": "basal cell carcinoma",
                "nd_clique": 7,
            },
            {
                "md5hash": "h_c1_a",
                "fitzpatrick": 3,
                "off_topic_sample": 0,
                "label_error": 0,
                "three_partition_label": "malignant",
                "label": "basal cell carcinoma",
                "nd_clique": 7,
            },
            {
                "md5hash": "h_ak",
                "fitzpatrick": 2,
                "off_topic_sample": 0,
                "label_error": 0,
                "three_partition_label": "malignant",
                "label": "actinic keratosis",
                "nd_clique": -1,
            },
            {
                "md5hash": "h_err",
                "fitzpatrick": -1,
                "off_topic_sample": 0,
                "label_error": 0,
                "three_partition_label": "benign",
                "label": "nevus",
                "nd_clique": -1,
            },
        ]
    )
    out = deduplicate_cleanpatrick_df(df)
    assert set(out["md5hash"]) == {"h_neg_a", "h_neg_b", "h_nan", "h_c1_a"}
    assert len(out) == 4


def test_detect_border_ruler_heuristic() -> None:
    clean = np.full((224, 224, 3), 210, dtype=np.uint8)
    has_ruler_clean, _ = detect_border_ruler_heuristic(clean)
    assert has_ruler_clean is False

    # Draw a long dark bar along bottom border covering > 12% of border area cleanly.
    ruler_img = clean.copy()
    ruler_img[185:220, 10:215, :] = 20
    has_ruler_marked, mask = detect_border_ruler_heuristic(ruler_img)
    assert has_ruler_marked is True
    assert mask.shape == (224, 224)
    assert mask.sum() > 0


def test_verify_disjoint_splits_and_binary_metrics_nan_safety() -> None:
    assert verify_disjoint_splits({"train": ["a", "b"], "val": ["c"], "test": ["d"]}) is True
    assert verify_disjoint_splits({"train": ["a", "b"], "val": ["b", "c"]}) is False
    with pytest.raises(ValueError):
        verify_disjoint_splits({"train": ["a", "b"], "val": ["b"]}, raise_on_overlap=True)

    # Zero positive denominator -> NaN TPR, finite FPR/specificity/accuracy
    res = compute_binary_metrics([0, 0, 0], [0, 1, 0])
    assert np.isnan(res["tpr"])
    assert res["fpr"] == pytest.approx(1.0 / 3.0)
    assert res["specificity"] == pytest.approx(2.0 / 3.0)
    assert res["accuracy"] == pytest.approx(2.0 / 3.0)

    fairness = compute_subgroup_fairness({"I-II": {"tpr": 0.9, "fpr": 0.1}})
    assert np.isnan(fairness["equalized_odds_gap"])


def test_clopper_pearson_and_cluster_bootstrap_nan_safety() -> None:
    assert np.isnan(clopper_pearson_ci(0, 0)[0])
    low0, high0 = clopper_pearson_ci(0, 10)
    assert low0 == 0.0 and 0.0 < high0 < 0.5
    low1, high1 = clopper_pearson_ci(10, 10)
    assert 0.5 < low1 < 1.0 and high1 == 1.0

    # All-negative sample yields NaN TPR; bootstrap returns (nan, nan) safely without raising
    nan_ci = patient_clustered_bootstrap_ci(
        y_true=[0, 0, 0, 0],
        y_pred_or_prob=[0, 1, 0, 0],
        cluster_ids=["p1", "p1", "p2", "p3"],
        metric_fn=lambda yt, yp: compute_binary_metrics(yt, yp)["tpr"],
        n_boot=50,
    )
    assert np.isnan(nan_ci[0]) and np.isnan(nan_ci[1])


def test_search_thresholds_joint_feasible_and_fallback() -> None:
    # Case 1: clean separation allows >= 0.70 constraints easily
    yt = [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0]
    probs = [0.85, 0.75, 0.15, 0.25, 0.70, 0.65, 0.20, 0.30, 0.55, 0.45, 0.10, 0.20]
    strata = ["I-II"] * 4 + ["III-IV"] * 4 + ["V-VI"] * 4
    profile = search_thresholds_joint(yt, probs, strata, base_model_id="track_a_baseline")
    assert profile.calibration_method == "joint_grid_search"
    assert set(profile.thresholds_by_stratum.keys()) == {"I-II", "III-IV", "V-VI"}
    assert profile.thresholds_by_stratum["V-VI"] <= profile.thresholds_by_stratum["I-II"]

    # Case 2: inverted probabilities in one stratum forces relaxation + unconstrained fallback
    probs_inv = [0.10, 0.15, 0.90, 0.85, 0.80, 0.75, 0.15, 0.20, 0.75, 0.70, 0.20, 0.25]
    fallback_profile = search_thresholds_joint(
        yt,
        probs_inv,
        strata,
        base_model_id="track_a_baseline",
    )
    for val in fallback_profile.thresholds_by_stratum.values():
        assert 0.05 <= val <= 0.95


def test_transforms_perturbations_and_gradcam() -> None:
    pil_img = Image.fromarray(np.full((256, 256, 3), 150, dtype=np.uint8))
    train_t = get_train_transform(224, modality="dermoscopic")(pil_img)
    eval_t = get_eval_transform(224, crop_mode="resize_only")(pil_img)
    assert train_t.shape == (3, 224, 224)
    assert eval_t.shape == (3, 224, 224)

    base_rgb = np.full((224, 224, 3), 180, dtype=np.uint8)
    r1 = apply_synthetic_ruler(base_rgb, seed=42, position="bottom_right", scale=0.45)
    r2 = apply_synthetic_ruler(base_rgb, seed=42, position="bottom_right", scale=0.45)
    probe = apply_ink_circle_probe(base_rgb, seed=42)
    assert np.array_equal(r1, r2)
    assert not np.array_equal(r1, base_rgb)
    assert not np.array_equal(probe, r1)
    assert probe.dtype == np.uint8 and probe.shape == (224, 224, 3)

    class _Block(nn.Module):
        def __init__(self, ch: int) -> None:
            super().__init__()
            self.conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
            self.act = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.conv(x))

    class _Stage(nn.Module):
        def __init__(self, ch: int) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_Block(ch)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.blocks[0](x)

    class _MiniConvNeXt(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Conv2d(3, 8, kernel_size=4, stride=4)
            self.stages = nn.ModuleList([_Stage(8)])
            self.head = nn.Linear(8, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feats = self.stages[-1](torch.relu(self.stem(x)))
            pooled = feats.mean(dim=(-2, -1))
            return self.head(pooled)

    model = _MiniConvNeXt()
    heatmap = compute_gradcam(model, torch.randn(1, 3, 224, 224), target_class=1)
    assert heatmap.shape == (224, 224)
    assert heatmap.dtype == np.float32
    assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0
