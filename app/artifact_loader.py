"""Local artifact loading, SHA-256 verification, and modality-guarded model caching."""

import hashlib
import os
from pathlib import Path

import pandas as pd
import streamlit as st
import timm
import torch
from safetensors.torch import load_file

from src.contracts.schemas import (
    EvaluationScorecard,
    Modality,
    ModelBundleManifest,
    SplitManifest,
    assert_modality,
)


def get_artifacts_dir() -> Path:
    """Resolve artifact directory cleanly from `AUDIT_ARTIFACTS_DIR` or `./artifacts`."""
    return Path(os.getenv("AUDIT_ARTIFACTS_DIR", "./artifacts"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@st.cache_data(show_spinner=False)
def load_bundle_metadata(
    artifacts_dir_str: str,
) -> tuple[SplitManifest, ModelBundleManifest, EvaluationScorecard, pd.DataFrame, pd.DataFrame]:
    """Load and validate frozen manifests and Parquet tables strictly from local disk."""
    base = Path(artifacts_dir_str)
    required = [
        "splits.json",
        "models_manifest.json",
        "scorecards.json",
        "audit_gallery.parquet",
        "val_calib_predictions.parquet",
    ]
    missing = [name for name in required if not (base / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required artifact file(s) in '{base}': {', '.join(missing)}"
        )

    splits = SplitManifest.model_validate_json((base / "splits.json").read_text(encoding="utf-8"))
    bundle = ModelBundleManifest.model_validate_json(
        (base / "models_manifest.json").read_text(encoding="utf-8")
    )
    scorecard = EvaluationScorecard.model_validate_json(
        (base / "scorecards.json").read_text(encoding="utf-8")
    )
    gallery_df = pd.read_parquet(base / "audit_gallery.parquet")
    val_calib_df = pd.read_parquet(base / "val_calib_predictions.parquet")
    return splits, bundle, scorecard, gallery_df, val_calib_df


@st.cache_resource(show_spinner=False)
def load_verified_model(
    artifacts_dir_str: str,
    model_id: str,
    expected_modality_value: str,
) -> torch.nn.Module:
    """Lazily load and SHA-256-verify a single modality-matched CPU classifier."""
    base = Path(artifacts_dir_str)
    bundle = ModelBundleManifest.model_validate_json(
        (base / "models_manifest.json").read_text(encoding="utf-8")
    )
    if model_id not in bundle.models:
        raise KeyError(f"Model '{model_id}' not present in models_manifest.json")

    entry = bundle.models[model_id]
    assert_modality(entry, Modality(expected_modality_value))

    ckpt_path = base / entry.checkpoint_relpath
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file missing locally: {ckpt_path}")

    actual_hash = _sha256_file(ckpt_path)
    if actual_hash != entry.sha256:
        raise ValueError(
            f"SHA-256 mismatch for {ckpt_path}: expected {entry.sha256}, got {actual_hash}"
        )

    model = timm.create_model(entry.backbone, pretrained=False, num_classes=2)
    if ckpt_path.suffix == ".safetensors":
        state_dict = load_file(str(ckpt_path), device="cpu")
    else:
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model
