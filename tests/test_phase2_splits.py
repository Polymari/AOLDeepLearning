"""Tests for Phase 2 Day-1 spikes, unified splits, and Python 3.9 FastDiME checks."""

import ast
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from offline_ml.track_a.day1_spike import run_day1_spike
from offline_ml.track_a.prepare_splits import build_all_splits
from offline_ml.track_b.day1_fastdime_check import run_fastdime_day1_check
from src.contracts.schemas import CfMode, SplitManifest, SplitRecord


def _save_rgb_jpg(path: Path, color: tuple[int, int, int], with_ruler: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((64, 64, 3), color, dtype=np.uint8)
    if with_ruler:
        arr[52:63, 4:60, :] = 15
    Image.fromarray(arr).save(path)


def _setup_synthetic_raw_datasets(tmp_path: Path, n_cp_vvi_pos: int = 20) -> Path:
    fitz_dir = tmp_path / "raw_fitz"
    pad_dir = tmp_path / "raw_pad"
    isic_dir = tmp_path / "raw_isic"
    (fitz_dir / "images").mkdir(parents=True)
    (pad_dir / "imgs_part_1").mkdir(parents=True)
    (isic_dir / "ISIC2018_Task3_Training_Input").mkdir(parents=True)

    # Synthetic Fitzpatrick17k + CleanPatrick rows
    f17_rows = []
    cp_rows = []
    idx = 0
    for fst, label_part, count in [
        (1, "benign", 16),
        (2, "malignant", 16),
        (3, "benign", 14),
        (4, "malignant", 14),
        (5, "benign", 12),
        (6, "malignant", n_cp_vvi_pos),
    ]:
        for _ in range(count):
            md5 = f"cp_{idx:04d}"
            idx += 1
            dx = "melanoma" if label_part == "malignant" else "nevus"
            _save_rgb_jpg(fitz_dir / "images" / f"{md5}.jpg", (180, 140, 120))
            f17_rows.append({"md5hash": md5, "three_partition_label": label_part, "label": dx})
            cp_rows.append(
                {
                    "md5hash": md5,
                    "fitzpatrick": fst,
                    "off_topic_sample": 0,
                    "label_error": 0,
                    "nd_clique": -1 if idx % 3 else (idx // 3),
                }
            )
    pd.DataFrame(f17_rows).to_csv(fitz_dir / "fitzpatrick17k.csv", index=False)
    cp_df = pd.DataFrame(cp_rows)

    # Synthetic PAD-UFES-20 (primary + missing FST + ACK)
    pad_rows = [
        {"img_id": "PAD_1", "patient_id": "p1", "diagnostic": "MEL",
         "fitspatrick": 2, "biopsed": True},
        {"img_id": "PAD_2", "patient_id": "p2", "diagnostic": "NEV",
         "fitspatrick": np.nan, "biopsed": False},
        {"img_id": "PAD_3", "patient_id": "p3", "diagnostic": "ACK",
         "fitspatrick": 3, "biopsed": True},
        {"img_id": "PAD_4", "patient_id": "p4", "diagnostic": "BCC",
         "fitspatrick": 5, "biopsed": True},
    ]
    for r in pad_rows:
        _save_rgb_jpg(pad_dir / "imgs_part_1" / f"{r['img_id']}.jpg", (170, 130, 110))
    pd.DataFrame(pad_rows).to_csv(pad_dir / "metadata.csv", index=False)

    # Synthetic ISIC 2018 Task 3 (lesion groups, ruler + clean images, AKIEC excluded)
    gt_rows = []
    grp_rows = []
    for k in range(30):
        img_id = f"ISIC_{k:04d}"
        lesion_id = f"LES_{k // 2:03d}"
        has_ruler = k < 10
        _save_rgb_jpg(
            isic_dir / "ISIC2018_Task3_Training_Input" / f"{img_id}.jpg",
            (205, 190, 180),
            with_ruler=has_ruler,
        )
        is_mel = 1 if (k // 2) % 3 == 0 else 0
        is_akiec = 1 if k == 29 else 0
        gt_rows.append(
            {
                "image": img_id,
                "MEL": float(is_mel and not is_akiec),
                "NV": float((not is_mel) and not is_akiec),
                "BCC": 0.0,
                "AKIEC": float(is_akiec),
                "BKL": 0.0,
                "DF": 0.0,
                "VASC": 0.0,
            }
        )
        grp_rows.append({"image": img_id, "lesion_id": lesion_id})
    pd.DataFrame(gt_rows).to_csv(isic_dir / "ISIC2018_Task3_Training_GroundTruth.csv", index=False)
    pd.DataFrame(grp_rows).to_csv(
        isic_dir / "ISIC2018_Task3_Training_LesionGroupings.csv",
        index=False,
    )

    cfg_path = tmp_path / "pipeline.yaml"
    cfg = {
        "seed": 42,
        "image_size": 224,
        "backbone": "convnext_tiny",
        "num_classes": 2,
        "raw_fitzpatrick_dir": str(fitz_dir),
        "fitzpatrick_backup_mirror": "https://example.invalid/mirror",
        "raw_pad_dir": str(pad_dir),
        "raw_isic_dir": str(isic_dir),
        "hf_repo_id": "xdxdxd82/derm-fairness-auditor-weights",
        "augment_mode": "dermdiff",
        "track_b_cf_mode": "fastdime_med",
        "track_b_audit_count": 10,
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (tmp_path / "cp_table.parquet").write_bytes(b"")
    cp_df.to_parquet(tmp_path / "cp_table.parquet", index=False)
    return cfg_path


def test_day1_spike_and_heuristic_fallback(tmp_path: Path) -> None:
    cfg_path = _setup_synthetic_raw_datasets(tmp_path, n_cp_vvi_pos=20)
    cp_df = pd.read_parquet(tmp_path / "cp_table.parquet")
    artifacts_dir = tmp_path / "artifacts"

    report = run_day1_spike(
        config_path=cfg_path,
        artifacts_dir=artifacts_dir,
        skip_dermdiff_bench=True,
        cleanpatrick_loader=lambda: cp_df,
    )
    assert report["track_a"]["track_a_enabled"] is True
    assert report["track_a"]["needs_60_20_20_reallocation"] is True
    assert report["dermdiff"]["recommended_augment_mode"] == "reweight_only"
    assert report["track_b_isic"]["ruler_label_source"] == "opencv_heuristic"
    assert report["track_b_isic"]["detected_ruler_count"] >= 8
    assert (artifacts_dir / "heuristic_ruler_labels.csv").is_file()
    assert (artifacts_dir / "heuristic_qa_grid.png").is_file()


def test_day1_spike_disables_track_a_when_decode_fails(tmp_path: Path) -> None:
    cfg_path = _setup_synthetic_raw_datasets(tmp_path, n_cp_vvi_pos=18)
    cp_df = pd.read_parquet(tmp_path / "cp_table.parquet")
    # Remove all JPEG files so decode rate drops to 0% even after mirror attempt.
    for jpg in (tmp_path / "raw_fitz" / "images").glob("*.jpg"):
        jpg.unlink()

    called = {"mirror": False}

    def _mirror(_cfg: dict[str, object]) -> bool:
        called["mirror"] = True
        return False

    artifacts_dir = tmp_path / "artifacts"
    report = run_day1_spike(
        config_path=cfg_path,
        artifacts_dir=artifacts_dir,
        skip_dermdiff_bench=True,
        cleanpatrick_loader=lambda: cp_df,
        backup_mirror_fetcher=_mirror,
    )
    assert called["mirror"] is True
    assert report["track_a"]["backup_mirror_attempted"] is True
    assert report["track_a"]["track_a_enabled"] is False


def test_prepare_splits_zero_overlap_and_track_b_worker(tmp_path: Path) -> None:
    cfg_path = _setup_synthetic_raw_datasets(tmp_path, n_cp_vvi_pos=20)
    cp_df = pd.read_parquet(tmp_path / "cp_table.parquet")
    artifacts_dir = tmp_path / "artifacts"

    run_day1_spike(
        config_path=cfg_path,
        artifacts_dir=artifacts_dir,
        skip_dermdiff_bench=True,
        cleanpatrick_loader=lambda: cp_df,
    )
    manifest = build_all_splits(
        config_path=cfg_path,
        artifacts_dir=artifacts_dir,
        cleanpatrick_loader=lambda: cp_df,
    )
    parsed_manifest = SplitManifest.model_validate_json(
        (artifacts_dir / "splits.json").read_text(encoding="utf-8")
    )
    assert manifest.zero_overlap_verified is True
    assert parsed_manifest.track_a_enabled is True
    assert parsed_manifest.pad_ufes_counts == {"external_ood": 3, "ack": 1}
    assert parsed_manifest.isic_counts["audit_test"] > 0
    assert parsed_manifest.isic_counts["debias_train"] > 0

    records_df = pd.read_parquet(artifacts_dir / "splits_records.parquet")
    for rec in records_df.to_dict(orient="records"):
        SplitRecord.model_validate(rec)

    # Ensure ISIC lesion groups never straddle debias_train and test
    isic_rows = records_df.loc[records_df["dataset_id"] == "isic_2018"]
    assert "AKIEC" not in set(isic_rows["diagnostic_raw"])
    train_lesions = set(
        isic_rows.loc[isic_rows["split"] == "debias_train", "patient_or_cluster_id"]
    )
    test_lesions = set(isic_rows.loc[isic_rows["split"] == "test", "patient_or_cluster_id"])
    assert train_lesions.isdisjoint(test_lesions)

    # Ensure isic_cf_input.csv populates Python 3.9 staging and updates fallback cleanly
    with (artifacts_dir / "isic_cf_input.csv").open("r", encoding="utf-8") as handle:
        cf_rows = list(csv.DictReader(handle))
    assert len(cf_rows) == parsed_manifest.isic_counts["audit_test"]

    fd_dir = tmp_path / "external" / "FastDiME_Med"
    (fd_dir / "splits").mkdir(parents=True)
    train_ids_file = fd_dir / "splits" / "train_ids.txt"
    train_ids_file.write_text(f"{cf_rows[0]['sample_id']}\n", encoding="utf-8")

    fd_report = run_fastdime_day1_check(
        artifacts_dir=artifacts_dir,
        fastdime_dir=fd_dir,
        pretrained_dir=tmp_path / "pretrained_models",
        datasets_root=tmp_path / "datasets" / "isic",
    )
    assert fd_report["split_disjoint"] is False
    assert fd_report["selected_cf_mode"] == CfMode.INPAINT_FALLBACK.value
    assert (tmp_path / "datasets" / "isic" / "train" / "shortcuts").is_dir()
    assert (tmp_path / "datasets" / "isic" / "train" / "non-shortcuts").is_dir()
    updated = json.loads((artifacts_dir / "day1_spike_report.json").read_text(encoding="utf-8"))
    assert updated["track_b_cf_mode"] == CfMode.INPAINT_FALLBACK.value


def test_day1_fastdime_check_has_no_src_or_pydantic_imports() -> None:
    worker_path = Path("offline_ml/track_b/day1_fastdime_check.py")
    tree = ast.parse(worker_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "src" not in imported_roots
    assert "pydantic" not in imported_roots
