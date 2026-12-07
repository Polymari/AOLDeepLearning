"""Frozen Pydantic v2 data contracts shared between offline pipelines and the UI."""

import math
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _nan_to_none(value: Any) -> Any:
    """Convert Pandas/PyArrow NaN or NAType scalars cleanly into `None`."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if type(value).__name__ in {"NAType", "NaTType"}:
        return None
    return value


class Modality(str, Enum):
    """Strict acquisition-domain partition separating Track A and Track B."""

    CLINICAL_PHOTO = "clinical_photo"
    DERMOSCOPIC = "dermoscopic"


class BinaryLabel(int, Enum):
    """Normalized binary malignancy target."""

    NON_MALIGNANT = 0
    MALIGNANT = 1


class AugmentMode(str, Enum):
    """Track A minority debiasing training mode."""

    DERMDIFF = "dermdiff"
    REWEIGHT_ONLY = "reweight_only"


class CfMode(str, Enum):
    """Track B offline counterfactual generator mode."""

    FASTDIME_MED = "fastdime_med"
    INPAINT_FALLBACK = "inpaint_fallback"


class FstStratum(str, Enum):
    """Fitzpatrick Skin Type reporting and calibration strata."""

    I_II = "I-II"
    III_IV = "III-IV"
    V_VI = "V-VI"
    III_VI = "III-VI"
    MISSING = "missing"


class ModalityMismatchError(ValueError):
    """Raised when a model checkpoint is invoked on the wrong imaging modality."""


class SplitRecord(BaseModel):
    """Per-sample split assignment row serialized in splits_records.parquet."""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    dataset_id: Literal["cleanpatrick", "pad_ufes_20", "isic_2018"]
    split: Literal["train", "val_calib", "test", "debias_train", "external_ood"]
    patient_or_cluster_id: str
    y_true: int | None = None
    diagnostic_raw: str
    fst_raw: str | None = None
    fst_stratum: FstStratum
    biopsed: bool | None = None
    has_ruler_shortcut: bool | None = None
    image_relpath: str

    @field_validator("y_true", "fst_raw", "biopsed", "has_ruler_shortcut", mode="before")
    @classmethod
    def _coerce_nulls(cls, value: Any) -> Any:
        return _nan_to_none(value)


class SplitManifest(BaseModel):
    """Top-level dataset split summary and leakage verification manifest (splits.json)."""

    model_config = ConfigDict(frozen=True)

    created_at: str
    seed: int
    track_a_enabled: bool
    track_b_cf_mode: CfMode
    cleanpatrick_counts: dict[str, int]
    pad_ufes_counts: dict[str, int]
    isic_counts: dict[str, int]
    zero_overlap_verified: bool


class ModelEntry(BaseModel):
    """Metadata and integrity pin for a trained classifier checkpoint."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    modality: Modality
    backbone: str
    image_size: int
    checkpoint_relpath: str
    hf_repo_id: str
    sha256: str
    requires_live_cpu_inference: bool = False
    augment_mode: AugmentMode | None = None


class ModelBundleManifest(BaseModel):
    """Manifest mapping model IDs to ModelEntry records (models_manifest.json)."""

    model_config = ConfigDict(frozen=True)

    models: dict[str, ModelEntry]


class ThresholdProfile(BaseModel):
    """Fitted global and per-FST decision thresholds anchored on val_calib."""

    model_config = ConfigDict(frozen=True)

    base_model_id: str
    calibration_method: Literal["joint_grid_search"]
    calibration_split: Literal["val_calib"]
    thresholds_by_stratum: dict[str, float]
    global_threshold: float = Field(ge=0.0, le=1.0)


class AuditSampleRecord(BaseModel):
    """Visual gallery showcase row stored in audit_gallery.parquet (<= 250/track)."""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    dataset_id: Literal["cleanpatrick", "pad_ufes_20", "isic_2018"]
    modality: Modality
    split: Literal["val_calib", "test", "external_ood"]
    patient_or_cluster_id: str
    y_true: int | None = None
    diagnostic_raw: str
    fst_raw: str | None = None
    fst_stratum: FstStratum
    biopsed: bool | None = None
    has_ruler_shortcut: bool | None = None
    image_relpath: str
    baseline_prob: float = Field(ge=0.0, le=1.0)
    variant_prob: float = Field(ge=0.0, le=1.0)
    baseline_gradcam_relpath: str
    variant_gradcam_relpath: str
    fastdime_cf_relpath: str | None = None
    fastdime_diff_relpath: str | None = None

    @field_validator(
        "y_true",
        "fst_raw",
        "biopsed",
        "has_ruler_shortcut",
        "fastdime_cf_relpath",
        "fastdime_diff_relpath",
        mode="before",
    )
    @classmethod
    def _coerce_nulls(cls, value: Any) -> Any:
        return _nan_to_none(value)


class ValCalibRecord(BaseModel):
    """Lightweight scalar prediction row across 100% of CleanPatrick val_calib."""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    y_true: int = Field(ge=0, le=1)
    fst_stratum: FstStratum
    patient_or_cluster_id: str
    baseline_prob: float = Field(ge=0.0, le=1.0)
    variant_prob: float = Field(ge=0.0, le=1.0)


def _none_to_nan(value: Any) -> Any:
    """Convert JSON `null` (`None`) on float/CI fields cleanly back to `float('nan')`."""
    return float("nan") if value is None else value


def _none_list_to_nan(value: Any) -> Any:
    """Convert `[null, null]` JSON CI arrays cleanly back to `[nan, nan]`."""
    if isinstance(value, list):
        return [float("nan") if v is None else v for v in value]
    return value


class StratumMetricRecord(BaseModel):
    """Subgroup sensitivity/false-positive estimates with dual 95% confidence intervals."""

    model_config = ConfigDict(frozen=True)

    n: int = Field(ge=0)
    n_pos: int = Field(ge=0)
    tpr: float
    tpr_clopper_ci: list[float]
    tpr_boot_ci: list[float]
    fpr: float
    fpr_clopper_ci: list[float]
    fpr_boot_ci: list[float]
    calibrated_threshold: float | None = None

    @field_validator("tpr", "fpr", mode="before")
    @classmethod
    def _coerce_float_nan(cls, value: Any) -> Any:
        return _none_to_nan(value)

    @field_validator(
        "tpr_clopper_ci", "tpr_boot_ci", "fpr_clopper_ci", "fpr_boot_ci", mode="before"
    )
    @classmethod
    def _coerce_ci_nans(cls, value: Any) -> Any:
        return _none_list_to_nan(value)


class TrackAPolicyScorecard(BaseModel):
    """Scorecard for one (model, threshold_policy, dataset_subset) combination."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    policy: Literal["global", "per_fst"]
    dataset_subset: str
    strata: dict[str, StratumMetricRecord]
    eod: float
    eod_boot_ci: list[float]
    delta_fpr: float
    delta_fpr_boot_ci: list[float]
    equalized_odds_gap: float
    equalized_odds_gap_boot_ci: list[float]

    @field_validator("eod", "delta_fpr", "equalized_odds_gap", mode="before")
    @classmethod
    def _coerce_gap_nan(cls, value: Any) -> Any:
        return _none_to_nan(value)

    @field_validator(
        "eod_boot_ci", "delta_fpr_boot_ci", "equalized_odds_gap_boot_ci", mode="before"
    )
    @classmethod
    def _coerce_gap_ci_nans(cls, value: Any) -> Any:
        return _none_list_to_nan(value)


class TrackBScorecard(BaseModel):
    """Dermoscopic shortcut, real-ruler gap, OOD probe, and CF proximity scorecard."""

    model_config = ConfigDict(frozen=True)

    cf_mode: CfMode
    clean_acc: float
    synthetic_ruler_acc: float
    delta_acc_pair: float
    delta_fpr_ruler: float
    real_ruler_tpr_gap: float
    real_ruler_fpr_gap: float
    ood_distractor_acc_drop: float
    cf_flip_rate: float
    cf_l1: float
    cf_lpips: float


class EvaluationScorecard(BaseModel):
    """Top-level evaluation scorecard contract (scorecards.json)."""

    model_config = ConfigDict(frozen=True)

    threshold_profiles: dict[str, ThresholdProfile]
    track_a_metrics: dict[str, TrackAPolicyScorecard]
    ack_sensitivity: dict[str, float]
    pad_qualitative_fst_v_vi: list[dict[str, Any]]
    track_b_metrics: dict[str, TrackBScorecard] | None = None


def assert_modality(model_entry: ModelEntry, expected_modality: Modality) -> None:
    """Verify a model checkpoint matches the active tab or script modality.

    Args:
        model_entry: Model metadata entry to inspect.
        expected_modality: Modality required by the caller.

    Raises:
        ModalityMismatchError: If `model_entry.modality` differs from `expected_modality`.
    """
    if model_entry.modality != expected_modality:
        raise ModalityMismatchError(
            f"Model '{model_entry.model_id}' has modality '{model_entry.modality.value}', "
            f"expected '{expected_modality.value}'."
        )
