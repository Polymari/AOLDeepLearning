"""Merge Track A and Track B offline artifacts into frozen validated runtime contracts."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Literal

import pandas as pd

from src.common.config import DEFAULT_CONFIG_PATH, load_pipeline_config
from src.contracts.schemas import (
    AuditSampleRecord,
    AugmentMode,
    EvaluationScorecard,
    Modality,
    ModelBundleManifest,
    ModelEntry,
    SplitManifest,
    TrackBScorecard,
    ValCalibRecord,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_checkpoint(ckpt_dir: Path, stem: str) -> Path | None:
    for ext in (".safetensors", ".pt"):
        candidate = ckpt_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def merge_artifacts(
    mode: Literal["track_a_only", "full"] = "track_a_only",
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    artifacts_dir: str | Path = "artifacts",
) -> tuple[ModelBundleManifest, EvaluationScorecard]:
    """Validate and merge Track A / Track B checkpoints, gallery, and scorecards."""
    cfg = load_pipeline_config(config_path)
    out_dir = Path(artifacts_dir)
    ckpt_dir = out_dir / "checkpoints"

    splits_text = (out_dir / "splits.json").read_text(encoding="utf-8")
    splits = SplitManifest.model_validate_json(splits_text)
    hf_repo_id = str(cfg["hf_repo_id"])
    backbone = str(cfg["backbone"])
    image_size = int(cfg["image_size"])

    models: dict[str, ModelEntry] = {}
    if splits.track_a_enabled:
        train_rep_path = out_dir / "track_a_training_report.json"
        train_rep = (
            json.loads(train_rep_path.read_text(encoding="utf-8"))
            if train_rep_path.is_file()
            else {}
        )
        eff_mode_str = train_rep.get("effective_augment_mode", "reweight_only")
        for model_id, aug_val in [
            ("track_a_baseline", None),
            ("track_a_augmented", AugmentMode(eff_mode_str)),
        ]:
            ckpt = _find_checkpoint(ckpt_dir, model_id)
            if ckpt is not None:
                models[model_id] = ModelEntry(
                    model_id=model_id,
                    modality=Modality.CLINICAL_PHOTO,
                    backbone=backbone,
                    image_size=image_size,
                    checkpoint_relpath=ckpt.relative_to(out_dir).as_posix(),
                    hf_repo_id=hf_repo_id,
                    sha256=_sha256_file(ckpt),
                    requires_live_cpu_inference=False,
                    augment_mode=aug_val,
                )

    if mode == "full":
        for model_id in ("track_b_baseline", "track_b_debiased"):
            ckpt = _find_checkpoint(ckpt_dir, model_id)
            if ckpt is not None:
                models[model_id] = ModelEntry(
                    model_id=model_id,
                    modality=Modality.DERMOSCOPIC,
                    backbone=backbone,
                    image_size=image_size,
                    checkpoint_relpath=ckpt.relative_to(out_dir).as_posix(),
                    hf_repo_id=hf_repo_id,
                    sha256=_sha256_file(ckpt),
                    requires_live_cpu_inference=True,
                    augment_mode=None,
                )

    bundle = ModelBundleManifest(models=models)
    (out_dir / "models_manifest.json").write_text(
        bundle.model_dump_json(indent=2), encoding="utf-8"
    )

    # Merge audit gallery
    gallery_frames: list[pd.DataFrame] = []
    if splits.track_a_enabled and (out_dir / "audit_gallery_track_a.parquet").is_file():
        gallery_frames.append(pd.read_parquet(out_dir / "audit_gallery_track_a.parquet"))
    if mode == "full" and (out_dir / "audit_gallery_track_b.parquet").is_file():
        gallery_frames.append(pd.read_parquet(out_dir / "audit_gallery_track_b.parquet"))

    if gallery_frames:
        merged_gallery = pd.concat(gallery_frames, ignore_index=True)
        for rec in merged_gallery.to_dict(orient="records"):
            AuditSampleRecord.model_validate(rec)
    else:
        merged_gallery = pd.DataFrame(columns=list(AuditSampleRecord.model_fields.keys()))
    merged_gallery.to_parquet(out_dir / "audit_gallery.parquet", index=False)

    # Ensure val_calib_predictions.parquet exists and is schema-valid
    val_calib_path = out_dir / "val_calib_predictions.parquet"
    if not val_calib_path.is_file():
        pd.DataFrame(columns=list(ValCalibRecord.model_fields.keys())).to_parquet(
            val_calib_path, index=False
        )
    else:
        vc_df = pd.read_parquet(val_calib_path)
        for rec in vc_df.to_dict(orient="records"):
            ValCalibRecord.model_validate(rec)

    # Merge scorecards
    sc_a_path = out_dir / "scorecards_track_a.json"
    if sc_a_path.is_file():
        sc_a_text = sc_a_path.read_text(encoding="utf-8")
        base_scorecard = EvaluationScorecard.model_validate_json(sc_a_text)
    else:
        base_scorecard = EvaluationScorecard(
            threshold_profiles={},
            track_a_metrics={},
            ack_sensitivity={},
            pad_qualitative_fst_v_vi=[],
            track_b_metrics=None,
        )

    track_b_metrics: dict[str, TrackBScorecard] | None = None
    sc_b_path = out_dir / "scorecards_track_b.json"
    if mode == "full" and sc_b_path.is_file():
        raw_b = json.loads(sc_b_path.read_text(encoding="utf-8"))
        track_b_metrics = {
            k: TrackBScorecard.model_validate(v) for k, v in raw_b.items()
        }

    final_scorecard = EvaluationScorecard(
        threshold_profiles=base_scorecard.threshold_profiles,
        track_a_metrics=base_scorecard.track_a_metrics,
        ack_sensitivity=base_scorecard.ack_sensitivity,
        pad_qualitative_fst_v_vi=base_scorecard.pad_qualitative_fst_v_vi,
        track_b_metrics=track_b_metrics,
    )
    (out_dir / "scorecards.json").write_text(
        final_scorecard.model_dump_json(indent=2), encoding="utf-8"
    )
    return bundle, final_scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Track A and Track B artifacts.")
    parser.add_argument("--mode", choices=["track_a_only", "full"], default="track_a_only")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    merge_artifacts(mode=args.mode, config_path=args.config, artifacts_dir=args.artifacts_dir)


if __name__ == "__main__":
    main()
