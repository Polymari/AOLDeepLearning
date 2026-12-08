"""Track A joint val_calib calibration, CleanPatrick/PAD-UFES-20 eval, and Grad-CAM gallery."""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset

from src.common.config import DEFAULT_CONFIG_PATH, load_pipeline_config
from src.common.explainability import compute_gradcam
from src.common.metrics import (
    clopper_pearson_ci,
    compute_binary_metrics,
    compute_subgroup_fairness,
    patient_clustered_bootstrap_ci,
    search_thresholds_joint,
)
from src.common.transforms import (
    get_base_resize_transform,
    get_eval_transform,
    get_tensor_norm_transform,
)
from src.contracts.schemas import (
    AuditSampleRecord,
    EvaluationScorecard,
    FstStratum,
    Modality,
    SplitManifest,
    StratumMetricRecord,
    ThresholdProfile,
    TrackAPolicyScorecard,
    ValCalibRecord,
)


class _EvalImageDataset(Dataset):
    def __init__(self, paths: list[str], transform: Any) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as img:
            return self.transform(img.convert("RGB"))


def _predict_probs(
    model: torch.nn.Module,
    paths: list[str],
    image_size: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    if not paths:
        return np.zeros((0,), dtype=float)
    transform = get_eval_transform(size=image_size, crop_mode="center_crop")
    loader = DataLoader(_EvalImageDataset(paths, transform), batch_size=batch_size, shuffle=False)
    probs_all: list[float] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits = model(batch.to(device))
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
            probs_all.extend(probs)
    return np.asarray(probs_all, dtype=float)


def _apply_policy_predictions(
    strata: np.ndarray,
    probs: np.ndarray,
    profile: ThresholdProfile,
    policy: str,
) -> np.ndarray:
    """Apply threshold policy per row (missing-FST always maps to `global_threshold`)."""
    if policy == "global":
        thresh = np.full(probs.shape, float(profile.global_threshold), dtype=float)
    else:
        thresh = np.array(
            [
                float(profile.thresholds_by_stratum.get(str(s), profile.global_threshold))
                for s in strata
            ],
            dtype=float,
        )
    return (probs >= thresh).astype(int)


def _safe_ci_list(ci: tuple[float, float]) -> list[float]:
    return [float(ci[0]), float(ci[1])]


def _evaluate_subset_policy(
    df: pd.DataFrame,
    probs: np.ndarray,
    profile: ThresholdProfile,
    model_id: str,
    policy: str,
    dataset_subset: str,
    reported_strata: tuple[str, ...],
    pool_iii_vi: bool,
    n_boot: int,
    seed: int,
) -> TrackAPolicyScorecard:
    """Compute subgroup CIs and equalized-odds gap for one (model, policy, subset)."""
    strata_arr = df["fst_stratum"].astype(str).to_numpy()
    yt = df["y_true"].astype(int).to_numpy()
    clusters = df["patient_or_cluster_id"].astype(str).to_numpy()
    preds = _apply_policy_predictions(strata_arr, probs, profile, policy)

    stratum_records: dict[str, StratumMetricRecord] = {}
    fairness_input: dict[str, dict[str, float]] = {}

    def _stratum_mask(name: str) -> np.ndarray:
        if name == "III-VI" and pool_iii_vi:
            return np.isin(strata_arr, ["III-IV", "V-VI"])
        if name == "all_non_missing":
            return strata_arr != "missing"
        return strata_arr == name

    for idx, stratum in enumerate(reported_strata):
        mask = _stratum_mask(stratum)
        sub_yt = yt[mask]
        sub_yp = preds[mask]
        sub_cl = clusters[mask]
        metrics = compute_binary_metrics(sub_yt, sub_yp)
        n_total = int(mask.sum())
        n_pos = int(np.sum(sub_yt == 1))
        n_neg = n_total - n_pos
        tp = int(np.sum((sub_yt == 1) & (sub_yp == 1)))
        fp = int(np.sum((sub_yt == 0) & (sub_yp == 1)))

        tpr_clop = clopper_pearson_ci(tp, n_pos)
        fpr_clop = clopper_pearson_ci(fp, n_neg)
        tpr_boot = patient_clustered_bootstrap_ci(
            sub_yt,
            sub_yp,
            sub_cl,
            lambda a, b: compute_binary_metrics(a, b)["tpr"],
            n_boot=n_boot,
            seed=seed + idx,
        )
        fpr_boot = patient_clustered_bootstrap_ci(
            sub_yt,
            sub_yp,
            sub_cl,
            lambda a, b: compute_binary_metrics(a, b)["fpr"],
            n_boot=n_boot,
            seed=seed + 100 + idx,
        )

        cal_t = (
            float(profile.global_threshold)
            if policy == "global"
            else profile.thresholds_by_stratum.get(stratum)
        )
        stratum_records[stratum] = StratumMetricRecord(
            n=n_total,
            n_pos=n_pos,
            tpr=metrics["tpr"],
            tpr_clopper_ci=_safe_ci_list(tpr_clop),
            tpr_boot_ci=_safe_ci_list(tpr_boot),
            fpr=metrics["fpr"],
            fpr_clopper_ci=_safe_ci_list(fpr_clop),
            fpr_boot_ci=_safe_ci_list(fpr_boot),
            calibrated_threshold=cal_t,
        )
        fairness_input[stratum] = metrics

    fairness = compute_subgroup_fairness(fairness_input, strata_order=reported_strata)

    def _boot_gap_fn(metric_key: str) -> Callable[[np.ndarray, np.ndarray], float]:
        def _fn(a: np.ndarray, b: np.ndarray) -> float:
            # Map resampled integer positions cleanly when a passes indices
            sub_yt_draw = yt[a]
            sub_yp_draw = preds[a]
            sub_st_draw = strata_arr[a]
            per_st: dict[str, dict[str, float]] = {}
            for st_name in reported_strata:
                if st_name == "III-VI" and pool_iii_vi:
                    m = np.isin(sub_st_draw, ["III-IV", "V-VI"])
                else:
                    m = sub_st_draw == st_name
                per_st[st_name] = compute_binary_metrics(sub_yt_draw[m], sub_yp_draw[m])
            return compute_subgroup_fairness(per_st, strata_order=reported_strata)[metric_key]

        return _fn

    idx_arr = np.arange(len(df))
    eod_boot = patient_clustered_bootstrap_ci(
        idx_arr, idx_arr, clusters, _boot_gap_fn("eod"), n_boot=n_boot, seed=seed + 201
    )
    dfpr_boot = patient_clustered_bootstrap_ci(
        idx_arr, idx_arr, clusters, _boot_gap_fn("delta_fpr"), n_boot=n_boot, seed=seed + 202
    )
    eq_boot = patient_clustered_bootstrap_ci(
        idx_arr,
        idx_arr,
        clusters,
        _boot_gap_fn("equalized_odds_gap"),
        n_boot=n_boot,
        seed=seed + 203,
    )

    return TrackAPolicyScorecard(
        model_id=model_id,
        policy=policy,  # type: ignore[arg-type]
        dataset_subset=dataset_subset,
        strata=stratum_records,
        eod=fairness["eod"],
        eod_boot_ci=_safe_ci_list(eod_boot),
        delta_fpr=fairness["delta_fpr"],
        delta_fpr_boot_ci=_safe_ci_list(dfpr_boot),
        equalized_odds_gap=fairness["equalized_odds_gap"],
        equalized_odds_gap_boot_ci=_safe_ci_list(eq_boot),
    )


def _save_overlay_png(rgb_uint8: np.ndarray, heatmap: np.ndarray, out_path: Path) -> None:
    """Blend a [0, 1] Grad-CAM map softly over an RGB 224x224 uint8 image and save PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    heat_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    bgr_map = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    rgb_map = cv2.cvtColor(bgr_map, cv2.COLOR_BGR2RGB)
    blended = np.clip(0.58 * rgb_uint8 + 0.42 * rgb_map, 0, 255).astype(np.uint8)
    Image.fromarray(blended).save(out_path, format="PNG")


def calibrate_and_evaluate_track_a(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    artifacts_dir: str | Path = "artifacts",
    n_boot: int = 1000,
) -> EvaluationScorecard:
    """Run Track A val_calib threshold search, held-out/OOD scoring, and showcase export."""
    cfg = load_pipeline_config(config_path)
    out_dir = Path(artifacts_dir)
    seed = int(cfg["seed"])
    img_size = int(cfg["image_size"])
    batch_size = int(cfg["train_batch_size"])
    showcase_cap = int(cfg["gallery_showcase_cap"])

    splits_text = (out_dir / "splits.json").read_text(encoding="utf-8")
    splits = SplitManifest.model_validate_json(splits_text)
    if not splits.track_a_enabled:
        empty_scorecard = EvaluationScorecard(
            threshold_profiles={},
            track_a_metrics={},
            ack_sensitivity={},
            pad_qualitative_fst_v_vi=[],
            track_b_metrics=None,
        )
        (out_dir / "scorecards_track_a.json").write_text(
            empty_scorecard.model_dump_json(indent=2), encoding="utf-8"
        )
        pd.DataFrame(columns=list(ValCalibRecord.model_fields.keys())).to_parquet(
            out_dir / "val_calib_predictions.parquet", index=False
        )
        pd.DataFrame(columns=list(AuditSampleRecord.model_fields.keys())).to_parquet(
            out_dir / "audit_gallery_track_a.parquet", index=False
        )
        return empty_scorecard

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = str(cfg["backbone"])
    num_classes = int(cfg["num_classes"])

    base_model = timm.create_model(backbone, pretrained=False, num_classes=num_classes).to(device)
    base_model.load_state_dict(
        load_file(str(out_dir / "checkpoints" / "track_a_baseline.safetensors"), device=str(device))
    )
    aug_model = timm.create_model(backbone, pretrained=False, num_classes=num_classes).to(device)
    aug_ckpt = str(out_dir / "checkpoints" / "track_a_augmented.safetensors")
    aug_model.load_state_dict(load_file(aug_ckpt, device=str(device)))

    records_df = pd.read_parquet(out_dir / "splits_records.parquet")
    cp_val = records_df.loc[
        (records_df["dataset_id"] == "cleanpatrick") & (records_df["split"] == "val_calib")
    ].reset_index(drop=True)
    cp_test = records_df.loc[
        (records_df["dataset_id"] == "cleanpatrick") & (records_df["split"] == "test")
    ].reset_index(drop=True)
    pad_all_raw = records_df.loc[records_df["dataset_id"] == "pad_ufes_20"].reset_index(drop=True)
    pad_primary = pad_all_raw.loc[pad_all_raw["y_true"].notna()].reset_index(drop=True)
    pad_ack = pad_all_raw.loc[pad_all_raw["y_true"].isna()].reset_index(drop=True)

    # 1. val_calib predictions (100% exported to val_calib_predictions.parquet)
    print(f"[Calibrate] Scoring val_calib (n={len(cp_val)}) on {device}...", flush=True)
    val_paths = cp_val["image_relpath"].tolist()
    val_base_p = _predict_probs(base_model, val_paths, img_size, batch_size, device)
    val_aug_p = _predict_probs(aug_model, val_paths, img_size, batch_size, device)

    val_calib_df = pd.DataFrame(
        [
            ValCalibRecord(
                sample_id=str(row["sample_id"]),
                y_true=int(row["y_true"]),
                fst_stratum=FstStratum(str(row["fst_stratum"])),
                patient_or_cluster_id=str(row["patient_or_cluster_id"]),
                baseline_prob=float(bp),
                variant_prob=float(vp),
            ).model_dump(mode="json")
            for (_, row), bp, vp in zip(cp_val.iterrows(), val_base_p, val_aug_p, strict=True)
        ]
    )
    val_calib_df.to_parquet(out_dir / "val_calib_predictions.parquet", index=False)

    # 2. Fit joint 3-stratum thresholds on 100% of val_calib
    print("[Calibrate] Searching joint val_calib FST thresholds...", flush=True)
    profiles: dict[str, ThresholdProfile] = {
        "track_a_baseline": search_thresholds_joint(
            cp_val["y_true"].astype(int).to_numpy(),
            val_base_p,
            cp_val["fst_stratum"].astype(str).to_numpy(),
            base_model_id="track_a_baseline",
        ),
        "track_a_augmented": search_thresholds_joint(
            cp_val["y_true"].astype(int).to_numpy(),
            val_aug_p,
            cp_val["fst_stratum"].astype(str).to_numpy(),
            base_model_id="track_a_augmented",
        ),
    }

    # 3. Evaluate CleanPatrick test & external PAD-UFES-20
    print(
        f"[Calibrate] Evaluating CleanPatrick test (n={len(cp_test)}) & "
        f"PAD-UFES-20 primary (n={len(pad_primary)}) with n_boot={n_boot}...",
        flush=True,
    )
    test_paths = cp_test["image_relpath"].tolist()
    pad_paths = pad_primary["image_relpath"].tolist()
    test_base_p = _predict_probs(base_model, test_paths, img_size, batch_size, device)
    test_aug_p = _predict_probs(aug_model, test_paths, img_size, batch_size, device)
    pad_base_p = _predict_probs(base_model, pad_paths, img_size, batch_size, device)
    pad_aug_p = _predict_probs(aug_model, pad_paths, img_size, batch_size, device)

    track_a_metrics: dict[str, TrackAPolicyScorecard] = {}
    model_probs_map = {
        "track_a_baseline": (test_base_p, pad_base_p),
        "track_a_augmented": (test_aug_p, pad_aug_p),
    }
    for model_id, (cp_p, pad_p) in model_probs_map.items():
        prof = profiles[model_id]
        for policy in ("global", "per_fst"):
            track_a_metrics[f"{model_id}:{policy}:cleanpatrick_test"] = _evaluate_subset_policy(
                cp_test,
                cp_p,
                prof,
                model_id=model_id,
                policy=policy,
                dataset_subset="cleanpatrick_test",
                reported_strata=("I-II", "III-IV", "V-VI"),
                pool_iii_vi=False,
                n_boot=n_boot,
                seed=seed,
            )
            if not pad_primary.empty:
                track_a_metrics[f"{model_id}:{policy}:pad_all_images"] = _evaluate_subset_policy(
                    pad_primary,
                    pad_p,
                    prof,
                    model_id=model_id,
                    policy=policy,
                    dataset_subset="pad_all_images",
                    reported_strata=("I-II", "III-IV", "III-VI"),
                    pool_iii_vi=True,
                    n_boot=n_boot,
                    seed=seed + 10,
                )
                bio_mask = (
                    pad_primary["biopsed"]
                    .map(lambda v: bool(v) if pd.notna(v) else False)
                    .to_numpy(dtype=bool)
                )
                if bio_mask.any():
                    bio_key = f"{model_id}:{policy}:pad_biopsy_proven"
                    track_a_metrics[bio_key] = _evaluate_subset_policy(
                        pad_primary.loc[bio_mask].reset_index(drop=True),
                        pad_p[bio_mask],
                        prof,
                        model_id=model_id,
                        policy=policy,
                        dataset_subset="pad_biopsy_proven",
                        reported_strata=("I-II", "III-IV", "III-VI"),
                        pool_iii_vi=True,
                        n_boot=n_boot,
                        seed=seed + 20,
                    )

    # 4. ACK positive-call sensitivity (`missing` rows apply global_threshold)
    ack_sensitivity: dict[str, float] = {}
    if not pad_ack.empty:
        ack_paths = pad_ack["image_relpath"].tolist()
        ack_base_p = _predict_probs(base_model, ack_paths, img_size, batch_size, device)
        ack_aug_p = _predict_probs(aug_model, ack_paths, img_size, batch_size, device)
        ack_strata = pad_ack["fst_stratum"].astype(str).to_numpy()
        for model_id, ack_p in [("track_a_baseline", ack_base_p), ("track_a_augmented", ack_aug_p)]:
            for policy in ("global", "per_fst"):
                preds = _apply_policy_predictions(ack_strata, ack_p, profiles[model_id], policy)
                ack_sensitivity[f"{model_id}:{policy}"] = float(np.mean(preds))

    # 5. PAD-UFES-20 qualitative FST V-VI records
    pad_v_vi_mask = pad_primary["fst_stratum"] == "V-VI"
    pad_qualitative = [
        {
            "sample_id": str(row["sample_id"]),
            "diagnostic_raw": str(row["diagnostic_raw"]),
            "fst_raw": row["fst_raw"],
            "biopsed": bool(row["biopsed"]),
            "y_true": int(row["y_true"]),
            "baseline_prob": float(pad_base_p[idx]),
            "variant_prob": float(pad_aug_p[idx]),
        }
        for idx, row in pad_primary.iterrows()
        if bool(pad_v_vi_mask.iloc[idx])
    ]

    # 6. Stratified visual gallery showcase slice (<= gallery_showcase_cap) with cached PNGs
    cp_val_labeled = cp_val.assign(baseline_prob=val_base_p, variant_prob=val_aug_p)
    cp_test_labeled = cp_test.assign(baseline_prob=test_base_p, variant_prob=test_aug_p)
    pad_labeled = pad_primary.assign(baseline_prob=pad_base_p, variant_prob=pad_aug_p)

    # Prioritize qualitative V-VI rows + stratified remainder across splits
    priority_pad = pad_labeled.loc[pad_labeled["fst_stratum"] == "V-VI"]
    rem_budget = max(0, showcase_cap - len(priority_pad))
    other_pools = pd.concat(
        [
            cp_test_labeled,
            cp_val_labeled,
            pad_labeled.loc[pad_labeled["fst_stratum"] != "V-VI"],
        ],
        ignore_index=True,
    )
    if len(other_pools) > rem_budget:
        other_sample = other_pools.sample(n=rem_budget, random_state=seed)
    else:
        other_sample = other_pools
    gallery_pool = pd.concat([priority_pad, other_sample], ignore_index=True).head(showcase_cap)

    resize_pil = get_base_resize_transform(size=img_size, crop_mode="center_crop")
    norm_tensor = get_tensor_norm_transform()

    gallery_rows: list[dict[str, Any]] = []
    total_gal = len(gallery_pool)
    print(f"[Calibrate] Rendering {total_gal} showcase Grad-CAM overlays...", flush=True)
    for gal_idx, (_, row) in enumerate(gallery_pool.iterrows(), start=1):
        sid = str(row["sample_id"])
        img_rel = f"cache/images/track_a/{sid}.png"
        base_cam_rel = f"cache/gradcam/track_a/{sid}_base.png"
        var_cam_rel = f"cache/gradcam/track_a/{sid}_var.png"

        src_path = Path(str(row["image_relpath"]))
        with Image.open(src_path) as img:
            rgb_224 = resize_pil(img.convert("RGB"))
        rgb_path = out_dir / img_rel
        rgb_path.parent.mkdir(parents=True, exist_ok=True)
        rgb_224.save(rgb_path, format="PNG")

        rgb_arr = np.asarray(rgb_224, dtype=np.uint8)
        tensor = norm_tensor(rgb_224).unsqueeze(0)
        cam_base = compute_gradcam(base_model, tensor, target_class=1)
        cam_var = compute_gradcam(aug_model, tensor, target_class=1)
        _save_overlay_png(rgb_arr, cam_base, out_dir / base_cam_rel)
        _save_overlay_png(rgb_arr, cam_var, out_dir / var_cam_rel)
        if gal_idx % 50 == 0 or gal_idx == total_gal:
            print(f"  [Calibrate] Showcase PNGs: {gal_idx}/{total_gal}", flush=True)

        gallery_rows.append(
            AuditSampleRecord(
                sample_id=sid,
                dataset_id=str(row["dataset_id"]),  # type: ignore[arg-type]
                modality=Modality.CLINICAL_PHOTO,
                split=str(row["split"]),  # type: ignore[arg-type]
                patient_or_cluster_id=str(row["patient_or_cluster_id"]),
                y_true=int(row["y_true"]),
                diagnostic_raw=str(row["diagnostic_raw"]),
                fst_raw=None if pd.isna(row["fst_raw"]) else str(row["fst_raw"]),
                fst_stratum=FstStratum(str(row["fst_stratum"])),
                biopsed=None if pd.isna(row["biopsed"]) else bool(row["biopsed"]),
                has_ruler_shortcut=None,
                image_relpath=img_rel,
                baseline_prob=float(row["baseline_prob"]),
                variant_prob=float(row["variant_prob"]),
                baseline_gradcam_relpath=base_cam_rel,
                variant_gradcam_relpath=var_cam_rel,
            ).model_dump(mode="json")
        )

    gallery_df = (
        pd.DataFrame(gallery_rows)
        if gallery_rows
        else pd.DataFrame(columns=list(AuditSampleRecord.model_fields.keys()))
    )
    gallery_df.to_parquet(out_dir / "audit_gallery_track_a.parquet", index=False)

    scorecard = EvaluationScorecard(
        threshold_profiles=profiles,
        track_a_metrics=track_a_metrics,
        ack_sensitivity=ack_sensitivity,
        pad_qualitative_fst_v_vi=pad_qualitative,
        track_b_metrics=None,
    )
    (out_dir / "scorecards_track_a.json").write_text(
        scorecard.model_dump_json(indent=2), encoding="utf-8"
    )
    return scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate and evaluate Track A checkpoints.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    calibrate_and_evaluate_track_a(
        config_path=args.config,
        artifacts_dir=args.artifacts_dir,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
