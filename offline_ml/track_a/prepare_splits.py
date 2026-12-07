"""Unified Track A and Track B stratified group-disjoint split generator."""

import argparse
import csv
import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

from src.common.config import DEFAULT_CONFIG_PATH, load_pipeline_config
from src.common.datasets import (
    detect_border_ruler_heuristic,
    load_cleanpatrick_dataframe,
    load_isic_2018_dataframe,
    load_pad_ufes_dataframe,
)
from src.common.metrics import verify_disjoint_splits
from src.contracts.schemas import CfMode, FstStratum, SplitManifest, SplitRecord


def _stratified_split_three_way(
    df: pd.DataFrame,
    seed: int,
    ratios: tuple[float, float, float],
) -> pd.Series:
    """Assign each row in `df` cleanly into `train`, `val_calib`, or `test`."""
    train_ratio, val_ratio, test_ratio = ratios
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    strata = (df["y_true"].astype(str) + "_" + df["fst_stratum"].astype(str)).to_numpy()
    value_counts = pd.Series(strata).value_counts()
    if (value_counts < 2).any():
        strata = df["y_true"].astype(str).to_numpy()

    idx = np.arange(len(df))
    splitter1 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=(val_ratio + test_ratio),
        random_state=seed,
    )
    train_idx, hold_idx = next(splitter1.split(idx, strata))

    hold_strata = strata[hold_idx]
    hold_counts = pd.Series(hold_strata).value_counts()
    if (hold_counts < 2).any():
        hold_strata = df.iloc[hold_idx]["y_true"].astype(str).to_numpy()

    rel_test = test_ratio / (val_ratio + test_ratio)
    splitter2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed + 1)
    val_sub_idx, test_sub_idx = next(splitter2.split(hold_idx, hold_strata))

    assignments = pd.Series("train", index=df.index, dtype="object")
    assignments.iloc[hold_idx[val_sub_idx]] = "val_calib"
    assignments.iloc[hold_idx[test_sub_idx]] = "test"
    return assignments


def _partition_isic_by_lesion(
    isic_df: pd.DataFrame,
    audit_count: int,
    seed: int,
    using_heuristic: bool,
) -> pd.Series:
    """Assign lesion_id groups cleanly into `test` (`isic_audit_test`) vs `debias_train`."""
    lesion_summary = (
        isic_df.groupby("patient_or_cluster_id")
        .agg(
            size=("sample_id", "count"),
            any_ruler=("has_ruler_shortcut", lambda s: bool(pd.Series(s).fillna(False).any())),
            mean_y=("y_true", "mean"),
        )
        .reset_index()
    )

    rng = np.random.default_rng(seed)
    ruler_lesions = lesion_summary.loc[lesion_summary["any_ruler"]].copy()
    clean_lesions = lesion_summary.loc[~lesion_summary["any_ruler"]].copy()

    ruler_order = ruler_lesions.iloc[rng.permutation(len(ruler_lesions))].reset_index(drop=True)
    clean_order = clean_lesions.iloc[rng.permutation(len(clean_lesions))].reset_index(drop=True)

    target_total = min(audit_count, len(isic_df))
    target_ruler_imgs = min(175, target_total) if using_heuristic else min(173, target_total)

    # Keep at least one ruler lesion for debias_train whenever >= 2 ruler lesions exist.
    max_ruler_lesions = max(0, len(ruler_order) - 1) if len(ruler_order) >= 2 else len(ruler_order)

    selected_lesions: set[str] = set()
    selected_count = 0
    for i, row in ruler_order.iterrows():
        if i >= max_ruler_lesions:
            break
        sz = int(row["size"])
        if selected_count + sz <= target_ruler_imgs or selected_count == 0:
            selected_lesions.add(str(row["patient_or_cluster_id"]))
            selected_count += sz
        if selected_count >= target_ruler_imgs:
            break

    # Fill remainder cleanly with clean lesions stratified by malignancy order.
    clean_mal = clean_order.loc[clean_order["mean_y"] >= 0.5]
    clean_ben = clean_order.loc[clean_order["mean_y"] < 0.5]
    interleaved = pd.concat(
        [
            clean_mal.assign(_rank=np.linspace(0, 1, len(clean_mal), endpoint=False)),
            clean_ben.assign(_rank=np.linspace(0, 1, len(clean_ben), endpoint=False)),
        ],
        ignore_index=True,
    ).sort_values("_rank", kind="mergesort")

    for _, row in interleaved.iterrows():
        if selected_count >= target_total:
            break
        sz = int(row["size"])
        if selected_count + sz <= target_total or len(selected_lesions) == 0:
            selected_lesions.add(str(row["patient_or_cluster_id"]))
            selected_count += sz

    return np.where(
        isic_df["patient_or_cluster_id"].isin(selected_lesions),
        "test",
        "debias_train",
    )


def build_all_splits(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    artifacts_dir: str | Path = "artifacts",
    cleanpatrick_loader: Callable[[], pd.DataFrame] | None = None,
) -> SplitManifest:
    """Generate unified leak-free split manifests, Parquet table, and Track B CSV."""
    cfg = load_pipeline_config(config_path)
    seed = int(cfg["seed"])
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spike_path = out_dir / "day1_spike_report.json"
    spike_data = json.loads(spike_path.read_text(encoding="utf-8")) if spike_path.is_file() else {}
    track_a_enabled = bool(spike_data.get("track_a", {}).get("track_a_enabled", True))
    default_cf = cfg.get("track_b_cf_mode", "fastdime_med")
    track_b_cf_mode = CfMode(spike_data.get("track_b_cf_mode", default_cf))

    records: list[dict[str, object]] = []
    cp_counts: dict[str, int] = {"train": 0, "val_calib": 0, "test": 0}
    split_checks: list[dict[str, set[str]]] = []

    # 1. Track A CleanPatrick splits
    fitz_csv = Path(cfg["raw_fitzpatrick_dir"]) / "fitzpatrick17k.csv"
    if track_a_enabled and fitz_csv.is_file():
        cp_df = load_cleanpatrick_dataframe(
            cfg["raw_fitzpatrick_dir"],
            cleanpatrick_loader=cleanpatrick_loader,
        )
        cp_valid = cp_df.loc[cp_df["image_relpath"].astype(str) != ""].copy().reset_index(drop=True)
        if len(cp_valid) >= 10:
            splits_70 = _stratified_split_three_way(cp_valid, seed=seed, ratios=(0.70, 0.15, 0.15))
            v_vi_val_pos = int(
                (
                    (splits_70 == "val_calib")
                    & (cp_valid["fst_stratum"] == "V-VI")
                    & (cp_valid["y_true"] == 1)
                ).sum()
            )
            if v_vi_val_pos < 30:
                cp_valid["split"] = _stratified_split_three_way(
                    cp_valid, seed=seed, ratios=(0.60, 0.20, 0.20)
                )
            else:
                cp_valid["split"] = splits_70

            cp_groups = {
                sp: set(cp_valid.loc[cp_valid["split"] == sp, "patient_or_cluster_id"])
                for sp in ("train", "val_calib", "test")
            }
            verify_disjoint_splits(cp_groups, raise_on_overlap=True)
            split_checks.append(cp_groups)
            cp_counts = {
                sp: int((cp_valid["split"] == sp).sum()) for sp in ("train", "val_calib", "test")
            }

            for _, row in cp_valid.iterrows():
                records.append(
                    SplitRecord(
                        sample_id=str(row["md5hash"]),
                        dataset_id="cleanpatrick",
                        split=str(row["split"]),  # type: ignore[arg-type]
                        patient_or_cluster_id=str(row["patient_or_cluster_id"]),
                        y_true=int(row["y_true"]),
                        diagnostic_raw=str(row["label"]),
                        fst_raw=str(int(row["fitzpatrick"])),
                        fst_stratum=FstStratum(str(row["fst_stratum"])),
                        biopsed=None,
                        has_ruler_shortcut=None,
                        image_relpath=str(row["image_relpath"]),
                    ).model_dump(mode="json")
                )
        else:
            track_a_enabled = False
    else:
        track_a_enabled = False

    # 2. External PAD-UFES-20 manifests (Primary + ACK)
    pad_counts: dict[str, int] = {"external_ood": 0, "ack": 0}
    pad_meta = Path(cfg["raw_pad_dir"]) / "metadata.csv"
    if pad_meta.is_file():
        primary_pad, ack_pad = load_pad_ufes_dataframe(cfg["raw_pad_dir"])
        pad_counts = {"external_ood": int(len(primary_pad)), "ack": int(len(ack_pad))}
        for _, row in pd.concat([primary_pad, ack_pad], ignore_index=True).iterrows():
            y_val = None if pd.isna(row["y_true"]) else int(row["y_true"])
            fst_val = row["fst_raw"]
            fst_raw = None if fst_val is None or pd.isna(fst_val) else str(fst_val)
            records.append(
                SplitRecord(
                    sample_id=str(row["img_id"]),
                    dataset_id="pad_ufes_20",
                    split="external_ood",
                    patient_or_cluster_id=str(row["patient_or_cluster_id"]),
                    y_true=y_val,
                    diagnostic_raw=str(row["diagnostic_upper"]),
                    fst_raw=fst_raw,
                    fst_stratum=FstStratum(str(row["fst_stratum"])),
                    biopsed=bool(row["biopsed"]),
                    has_ruler_shortcut=None,
                    image_relpath=str(row["image_relpath"]),
                ).model_dump(mode="json")
            )

    # 3. Track B ISIC 2018 Task 3 splits
    isic_counts: dict[str, int] = {"debias_train": 0, "audit_test": 0}
    raw_isic_dir = Path(cfg["raw_isic_dir"])
    canonical_csv = raw_isic_dir / "isic_ruler_shortcut_labels.csv"
    heuristic_csv = out_dir / "heuristic_ruler_labels.csv"
    ruler_csv = (
        canonical_csv
        if canonical_csv.is_file()
        else (heuristic_csv if heuristic_csv.is_file() else None)
    )
    using_heuristic = not canonical_csv.is_file()

    isic_gt = raw_isic_dir / "ISIC2018_Task3_Training_GroundTruth.csv"
    isic_cf_rows: list[dict[str, object]] = []
    if isic_gt.is_file():
        isic_df = load_isic_2018_dataframe(raw_isic_dir, ruler_labels_csv=ruler_csv)
        if isic_df["has_ruler_shortcut"].isna().any():
            detected = []
            for _, row in isic_df.iterrows():
                img_path = Path(str(row["image_relpath"]))
                flag = False
                if img_path.is_file():
                    with Image.open(img_path) as img:
                        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
                    flag, _ = detect_border_ruler_heuristic(arr)
                detected.append(bool(flag))
            isic_df["has_ruler_shortcut"] = detected

        isic_df["split"] = _partition_isic_by_lesion(
            isic_df,
            audit_count=int(cfg["track_b_audit_count"]),
            seed=seed,
            using_heuristic=using_heuristic,
        )
        isic_groups = {
            sp: set(isic_df.loc[isic_df["split"] == sp, "patient_or_cluster_id"])
            for sp in ("debias_train", "test")
        }
        verify_disjoint_splits(isic_groups, raise_on_overlap=True)
        split_checks.append(isic_groups)
        isic_counts = {
            "debias_train": int((isic_df["split"] == "debias_train").sum()),
            "audit_test": int((isic_df["split"] == "test").sum()),
        }

        for _, row in isic_df.iterrows():
            rec = SplitRecord(
                sample_id=str(row["sample_id"]),
                dataset_id="isic_2018",
                split=str(row["split"]),  # type: ignore[arg-type]
                patient_or_cluster_id=str(row["patient_or_cluster_id"]),
                y_true=int(row["y_true"]),
                diagnostic_raw=str(row["diagnostic_raw"]),
                fst_raw=None,
                fst_stratum=FstStratum.MISSING,
                biopsed=None,
                has_ruler_shortcut=bool(row["has_ruler_shortcut"]),
                image_relpath=str(row["image_relpath"]),
            ).model_dump(mode="json")
            records.append(rec)
            if rec["split"] == "test":
                isic_cf_rows.append(
                    {
                        "sample_id": rec["sample_id"],
                        "dataset_id": rec["dataset_id"],
                        "split": rec["split"],
                        "patient_or_cluster_id": rec["patient_or_cluster_id"],
                        "y_true": rec["y_true"],
                        "diagnostic_raw": rec["diagnostic_raw"],
                        "has_ruler_shortcut": rec["has_ruler_shortcut"],
                        "image_relpath": rec["image_relpath"],
                    }
                )

    manifest = SplitManifest(
        created_at=datetime.now(timezone.utc).isoformat(),
        seed=seed,
        track_a_enabled=track_a_enabled,
        track_b_cf_mode=track_b_cf_mode,
        cleanpatrick_counts=cp_counts,
        pad_ufes_counts=pad_counts,
        isic_counts=isic_counts,
        zero_overlap_verified=all(verify_disjoint_splits(grp) for grp in split_checks),
    )

    (out_dir / "splits.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    records_df = pd.DataFrame(records)
    if records_df.empty:
        records_df = pd.DataFrame(columns=list(SplitRecord.model_fields.keys()))
    records_df.to_parquet(out_dir / "splits_records.parquet", index=False)

    cf_fieldnames = [
        "sample_id",
        "dataset_id",
        "split",
        "patient_or_cluster_id",
        "y_true",
        "diagnostic_raw",
        "has_ruler_shortcut",
        "image_relpath",
    ]
    with (out_dir / "isic_cf_input.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cf_fieldnames)
        writer.writeheader()
        for row in isic_cf_rows:
            writer.writerow(row)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate unified Track A and Track B splits.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    build_all_splits(config_path=args.config, artifacts_dir=args.artifacts_dir)


if __name__ == "__main__":
    main()
