"""Contract validation tests for frozen Pydantic v2 artifact schemas."""

import pytest
from pydantic import ValidationError

from src.contracts.schemas import (
    AuditSampleRecord,
    AugmentMode,
    CfMode,
    EvaluationScorecard,
    FstStratum,
    Modality,
    ModalityMismatchError,
    ModelBundleManifest,
    ModelEntry,
    SplitManifest,
    SplitRecord,
    StratumMetricRecord,
    ThresholdProfile,
    TrackAPolicyScorecard,
    TrackBScorecard,
    ValCalibRecord,
    assert_modality,
)


def _sample_stratum_record(threshold: float | None = 0.5) -> StratumMetricRecord:
    return StratumMetricRecord(
        n=50,
        n_pos=20,
        tpr=0.80,
        tpr_clopper_ci=[0.56, 0.94],
        tpr_boot_ci=[0.60, 0.92],
        fpr=0.10,
        fpr_clopper_ci=[0.02, 0.27],
        fpr_boot_ci=[0.03, 0.22],
        calibrated_threshold=threshold,
    )


def test_split_manifest_and_record_frozen() -> None:
    manifest = SplitManifest(
        created_at="2026-12-07T00:00:00Z",
        seed=42,
        track_a_enabled=True,
        track_b_cf_mode=CfMode.FASTDIME_MED,
        cleanpatrick_counts={"train": 100, "val_calib": 25, "test": 25},
        pad_ufes_counts={"external_ood": 80, "ack": 20},
        isic_counts={"debias_train": 500, "audit_test": 250},
        zero_overlap_verified=True,
    )
    assert manifest.track_b_cf_mode == CfMode.FASTDIME_MED
    with pytest.raises(ValidationError):
        manifest.seed = 7  # type: ignore[misc]

    row = SplitRecord(
        sample_id="cp_001",
        dataset_id="cleanpatrick",
        split="val_calib",
        patient_or_cluster_id="clique_4",
        y_true=1,
        diagnostic_raw="melanoma",
        fst_raw="5",
        fst_stratum=FstStratum.V_VI,
        biopsed=True,
        has_ruler_shortcut=None,
        image_relpath="data/raw/fitzpatrick17k/images/abc.jpg",
    )
    assert row.fst_stratum == FstStratum.V_VI


def test_evaluation_scorecard_and_embedded_thresholds() -> None:
    profile = ThresholdProfile(
        base_model_id="track_a_augmented",
        calibration_method="joint_grid_search",
        calibration_split="val_calib",
        thresholds_by_stratum={"I-II": 0.55, "III-IV": 0.50, "V-VI": 0.40},
        global_threshold=0.50,
    )
    policy_card = TrackAPolicyScorecard(
        model_id="track_a_augmented",
        policy="per_fst",
        dataset_subset="cleanpatrick_test",
        strata={
            "I-II": _sample_stratum_record(0.55),
            "III-IV": _sample_stratum_record(0.50),
            "V-VI": _sample_stratum_record(0.40),
        },
        eod=0.04,
        eod_boot_ci=[0.01, 0.09],
        delta_fpr=0.03,
        delta_fpr_boot_ci=[0.00, 0.08],
        equalized_odds_gap=0.04,
        equalized_odds_gap_boot_ci=[0.01, 0.09],
    )
    track_b_card = TrackBScorecard(
        cf_mode=CfMode.INPAINT_FALLBACK,
        clean_acc=0.90,
        synthetic_ruler_acc=0.86,
        delta_acc_pair=0.04,
        delta_fpr_ruler=0.05,
        real_ruler_tpr_gap=0.03,
        real_ruler_fpr_gap=0.07,
        ood_distractor_acc_drop=0.02,
        cf_flip_rate=0.18,
        cf_l1=0.06,
        cf_lpips=0.09,
    )
    scorecard = EvaluationScorecard(
        threshold_profiles={"track_a_augmented": profile},
        track_a_metrics={"track_a_augmented:per_fst:cleanpatrick_test": policy_card},
        ack_sensitivity={"track_a_augmented:per_fst": 0.31},
        pad_qualitative_fst_v_vi=[{"sample_id": "pad_1", "fst_raw": "5", "y_true": 1}],
        track_b_metrics={"track_b_debiased": track_b_card},
    )
    reparsed = EvaluationScorecard.model_validate_json(scorecard.model_dump_json())
    assert reparsed.threshold_profiles["track_a_augmented"].thresholds_by_stratum["V-VI"] == 0.40
    assert reparsed.track_b_metrics is not None
    assert reparsed.track_b_metrics["track_b_debiased"].cf_mode == CfMode.INPAINT_FALLBACK


def test_audit_gallery_and_val_calib_records_reject_invalid_values() -> None:
    gallery = AuditSampleRecord(
        sample_id="ISIC_0001",
        dataset_id="isic_2018",
        modality=Modality.DERMOSCOPIC,
        split="test",
        patient_or_cluster_id="isic_lesion_12",
        y_true=0,
        diagnostic_raw="NV",
        fst_raw=None,
        fst_stratum=FstStratum.MISSING,
        biopsed=None,
        has_ruler_shortcut=False,
        image_relpath="cache/images/ISIC_0001.png",
        baseline_prob=0.12,
        variant_prob=0.09,
        baseline_gradcam_relpath="cache/gradcam/ISIC_0001_base.png",
        variant_gradcam_relpath="cache/gradcam/ISIC_0001_var.png",
        fastdime_cf_relpath="cache/fastdime/ISIC_0001_cf.png",
        fastdime_diff_relpath="cache/fastdime/ISIC_0001_diff.png",
    )
    assert gallery.baseline_prob == pytest.approx(0.12)

    calib = ValCalibRecord(
        sample_id="cp_002",
        y_true=1,
        fst_stratum=FstStratum.III_IV,
        patient_or_cluster_id="clique_9",
        baseline_prob=0.61,
        variant_prob=0.73,
    )
    assert calib.y_true == 1

    with pytest.raises(ValidationError):
        AuditSampleRecord(
            sample_id="bad_prob",
            dataset_id="cleanpatrick",
            modality=Modality.CLINICAL_PHOTO,
            split="test",
            patient_or_cluster_id="singleton_1",
            y_true=1,
            diagnostic_raw="melanoma",
            fst_raw="2",
            fst_stratum=FstStratum.I_II,
            biopsed=None,
            has_ruler_shortcut=None,
            image_relpath="cache/images/bad.png",
            baseline_prob=1.5,
            variant_prob=0.4,
            baseline_gradcam_relpath="a.png",
            variant_gradcam_relpath="b.png",
        )

    with pytest.raises(ValidationError):
        ThresholdProfile(
            base_model_id="m",
            calibration_method="grid_search_1d",  # type: ignore[arg-type]
            calibration_split="val_calib",
            thresholds_by_stratum={"I-II": 0.5, "III-IV": 0.5, "V-VI": 0.5},
            global_threshold=0.5,
        )


def test_assert_modality_guard() -> None:
    clinical_entry = ModelEntry(
        model_id="track_a_augmented",
        modality=Modality.CLINICAL_PHOTO,
        backbone="convnext_tiny",
        image_size=224,
        checkpoint_relpath="checkpoints/track_a_augmented.safetensors",
        hf_repo_id="xdxdxd82/derm-fairness-auditor-weights",
        sha256="deadbeef",
        requires_live_cpu_inference=False,
        augment_mode=AugmentMode.REWEIGHT_ONLY,
    )
    bundle = ModelBundleManifest(models={"track_a_augmented": clinical_entry})
    assert_modality(bundle.models["track_a_augmented"], Modality.CLINICAL_PHOTO)

    with pytest.raises(ModalityMismatchError):
        assert_modality(clinical_entry, Modality.DERMOSCOPIC)
