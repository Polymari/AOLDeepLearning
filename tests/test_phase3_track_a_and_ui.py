"""Integration tests for Phase 3 Track A training, calibration, merger, and loader guards."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import timm
import yaml
from PIL import Image
from safetensors.torch import save_file

from app.artifact_loader import load_verified_model
from offline_ml.merge_artifacts import merge_artifacts
from offline_ml.track_a.augment_dermdiff import run_dermdiff_or_reweight
from offline_ml.track_a.calibrate_and_eval import calibrate_and_evaluate_track_a
from offline_ml.track_a.prepare_splits import build_all_splits
from offline_ml.track_a.train_classifier import train_track_a_models
from src.contracts.schemas import (
    AuditSampleRecord,
    CfMode,
    EvaluationScorecard,
    Modality,
    ModalityMismatchError,
    ModelBundleManifest,
    ModelEntry,
    ValCalibRecord,
)


def _write_img(path: Path, val: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((64, 64, 3), val, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def test_phase3_track_a_pipeline_end_to_end(tmp_path: Path) -> None:
    fitz_dir = tmp_path / "raw_fitz"
    pad_dir = tmp_path / "raw_pad"
    isic_dir = tmp_path / "raw_isic"
    (fitz_dir / "images").mkdir(parents=True)
    (pad_dir / "imgs_part_1").mkdir(parents=True)
    (isic_dir / "ISIC2018_Task3_Training_Input").mkdir(parents=True)

    f17_rows = []
    cp_rows = []
    idx = 0
    for fst, label_part, count in [
        (1, "benign", 12),
        (2, "malignant", 12),
        (3, "benign", 12),
        (4, "malignant", 12),
        (5, "benign", 12),
        (6, "malignant", 12),
    ]:
        for _ in range(count):
            md5 = f"cp_{idx:04d}"
            idx += 1
            _write_img(fitz_dir / "images" / f"{md5}.jpg", 200 if label_part == "malignant" else 90)
            f17_rows.append(
                {
                    "md5hash": md5,
                    "three_partition_label": label_part,
                    "label": "melanoma" if label_part == "malignant" else "nevus",
                }
            )
            cp_rows.append(
                {
                    "md5hash": md5,
                    "fitzpatrick": fst,
                    "off_topic_sample": 0,
                    "label_error": 0,
                    "nd_clique": -1,
                }
            )
    pd.DataFrame(f17_rows).to_csv(fitz_dir / "fitzpatrick17k.csv", index=False)
    cp_df = pd.DataFrame(cp_rows)

    pad_rows = [
        {"img_id": "PAD_1", "patient_id": "p1", "diagnostic": "MEL",
         "fitspatrick": 1, "biopsed": True},
        {"img_id": "PAD_2", "patient_id": "p2", "diagnostic": "NEV",
         "fitspatrick": 2, "biopsed": False},
        {"img_id": "PAD_3", "patient_id": "p3", "diagnostic": "BCC",
         "fitspatrick": 3, "biopsed": True},
        {"img_id": "PAD_4", "patient_id": "p4", "diagnostic": "SEK",
         "fitspatrick": np.nan, "biopsed": False},
        {"img_id": "PAD_5", "patient_id": "p5", "diagnostic": "MEL",
         "fitspatrick": 5, "biopsed": True},
        {"img_id": "PAD_6", "patient_id": "p6", "diagnostic": "ACK",
         "fitspatrick": np.nan, "biopsed": False},
    ]
    for r in pad_rows:
        _write_img(pad_dir / "imgs_part_1" / f"{r['img_id']}.jpg", 150)
    pd.DataFrame(pad_rows).to_csv(pad_dir / "metadata.csv", index=False)

    cfg_path = tmp_path / "pipeline.yaml"
    cfg = {
        "seed": 42,
        "image_size": 224,
        "backbone": "convnext_tiny",
        "num_classes": 2,
        "raw_fitzpatrick_dir": str(fitz_dir),
        "raw_pad_dir": str(pad_dir),
        "raw_isic_dir": str(isic_dir),
        "hf_repo_id": "xdxdxd82/derm-fairness-auditor-weights",
        "augment_mode": "dermdiff",
        "track_b_cf_mode": CfMode.INPAINT_FALLBACK.value,
        "train_epochs": 1,
        "train_batch_size": 8,
        "train_lr": 1e-4,
        "train_weight_decay": 1e-2,
        "reweight_max_cap": 5.0,
        "gallery_showcase_cap": 4,
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    artifacts_dir = tmp_path / "artifacts"
    build_all_splits(
        config_path=cfg_path,
        artifacts_dir=artifacts_dir,
        cleanpatrick_loader=lambda: cp_df,
    )

    dd_report = run_dermdiff_or_reweight(config_path=cfg_path, artifacts_dir=artifacts_dir)
    assert dd_report["effective_augment_mode"] == "reweight_only"

    tr_report = train_track_a_models(
        config_path=cfg_path,
        artifacts_dir=artifacts_dir,
        epochs_override=1,
        pretrained=False,
    )
    assert tr_report["status"] == "ok"
    assert (artifacts_dir / "checkpoints" / "track_a_baseline.safetensors").is_file()
    assert (artifacts_dir / "checkpoints" / "track_a_augmented.safetensors").is_file()

    scorecard_a = calibrate_and_evaluate_track_a(
        config_path=cfg_path,
        artifacts_dir=artifacts_dir,
        n_boot=15,
    )
    assert "track_a_baseline" in scorecard_a.threshold_profiles
    assert "track_a_augmented" in scorecard_a.threshold_profiles
    assert scorecard_a.track_b_metrics is None
    assert "track_a_augmented:per_fst" in scorecard_a.ack_sensitivity
    assert len(scorecard_a.pad_qualitative_fst_v_vi) == 1

    bundle, final_sc = merge_artifacts(
        mode="track_a_only",
        config_path=cfg_path,
        artifacts_dir=artifacts_dir,
    )
    assert set(bundle.models.keys()) == {"track_a_baseline", "track_a_augmented"}
    assert all(not entry.requires_live_cpu_inference for entry in bundle.models.values())
    assert final_sc.track_b_metrics is None

    # Validate 100% val_calib rows exported independently of gallery showcase cap (=4)
    vc_df = pd.read_parquet(artifacts_dir / "val_calib_predictions.parquet")
    assert len(vc_df) > 4
    for rec in vc_df.to_dict(orient="records"):
        ValCalibRecord.model_validate(rec)

    gal_df = pd.read_parquet(artifacts_dir / "audit_gallery.parquet")
    assert len(gal_df) == 4
    for rec in gal_df.to_dict(orient="records"):
        AuditSampleRecord.model_validate(rec)
        assert (artifacts_dir / rec["image_relpath"]).is_file()
        assert (artifacts_dir / rec["baseline_gradcam_relpath"]).is_file()

    EvaluationScorecard.model_validate_json((artifacts_dir / "scorecards.json").read_text())


def test_load_verified_model_enforces_modality_and_sha256(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "track_a_baseline.safetensors"
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=2)
    state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state_dict, str(ckpt_path))

    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    bundle = ModelBundleManifest(
        models={
            "track_a_baseline": ModelEntry(
                model_id="track_a_baseline",
                modality=Modality.CLINICAL_PHOTO,
                backbone="convnext_tiny",
                image_size=224,
                checkpoint_relpath="checkpoints/track_a_baseline.safetensors",
                hf_repo_id="xdxdxd82/derm-fairness-auditor-weights",
                sha256=sha,
                requires_live_cpu_inference=False,
            )
        }
    )
    (tmp_path / "models_manifest.json").write_text(
        bundle.model_dump_json(indent=2), encoding="utf-8"
    )

    # Wrong modality triggers ModalityMismatchError cleanly
    with pytest.raises(ModalityMismatchError):
        load_verified_model(str(tmp_path), "track_a_baseline", Modality.DERMOSCOPIC.value)

    # Corrupted SHA-256 fails loudly
    updated_entry = bundle.models["track_a_baseline"].model_copy(update={"sha256": "0" * 64})
    bad_bundle = ModelBundleManifest(models={"track_a_baseline": updated_entry})
    (tmp_path / "models_manifest.json").write_text(
        bad_bundle.model_dump_json(indent=2), encoding="utf-8"
    )
    load_verified_model.clear()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_model(str(tmp_path), "track_a_baseline", Modality.CLINICAL_PHOTO.value)
