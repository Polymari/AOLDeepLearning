"""Tab 1: Clinical Skin-Tone Fairness (Track A) with live full-val_calib slider math."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.common.metrics import compute_binary_metrics, compute_subgroup_fairness
from src.contracts.schemas import EvaluationScorecard, SplitManifest

STRATA_TUPLE = ("I-II", "III-IV", "V-VI")


def compute_live_val_calib_summary(
    val_calib_df: pd.DataFrame,
    prob_col: str,
    thresholds: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Recompute TPR/FPR/EOD/delta_FPR directly over 100% of `val_calib_predictions.parquet`."""
    rows: list[dict[str, float | int | str]] = []
    stratum_dict: dict[str, dict[str, float]] = {}

    for stratum in STRATA_TUPLE:
        sub = val_calib_df.loc[val_calib_df["fst_stratum"] == stratum]
        tau = float(thresholds[stratum])
        yt = sub["y_true"].astype(int).to_numpy() if not sub.empty else np.zeros((0,), dtype=int)
        probs = (
            sub[prob_col].astype(float).to_numpy()
            if not sub.empty
            else np.zeros((0,), dtype=float)
        )
        yp = (probs >= tau).astype(int)
        metrics = compute_binary_metrics(yt, yp)
        stratum_dict[stratum] = metrics
        rows.append(
            {
                "Stratum": stratum,
                "n": int(len(sub)),
                "Threshold": tau,
                "TPR": metrics["tpr"],
                "FPR": metrics["fpr"],
                "Accuracy": metrics["accuracy"],
            }
        )

    fairness = compute_subgroup_fairness(stratum_dict, strata_order=STRATA_TUPLE)
    return pd.DataFrame(rows), fairness


def _fmt_metric(val: float) -> str:
    return "N/A" if not np.isfinite(val) else f"{val:.3f}"


def _fmt_ci(ci: list[float]) -> list[str]:
    return [_fmt_metric(x) for x in ci]


def render_clinical_fairness_tab(
    artifacts_dir: Path,
    splits: SplitManifest,
    scorecard: EvaluationScorecard,
    gallery_df: pd.DataFrame,
    val_calib_df: pd.DataFrame,
) -> None:
    """Render Tab 1 (CleanPatrick + PAD-UFES-20 clinical auditing and sliders)."""
    st.subheader("Clinical Skin-Tone Fairness — Track A")
    if not splits.track_a_enabled or not scorecard.track_a_metrics:
        st.info("Track A Clinical Fairness pipeline is disabled or has not yet produced metrics.")
        return

    available_models = sorted(scorecard.threshold_profiles.keys())
    col_ctrl1, col_ctrl2 = st.columns(2)
    with col_ctrl1:
        selected_model = st.selectbox(
            "Model Variant",
            options=available_models,
            index=min(len(available_models) - 1, 1),
            key="track_a_model",
        )
    with col_ctrl2:
        selected_policy = st.selectbox(
            "Threshold Policy",
            options=["per_fst", "global"],
            key="track_a_policy",
        )

    profile = scorecard.threshold_profiles[selected_model]
    prob_col = "baseline_prob" if selected_model == "track_a_baseline" else "variant_prob"

    st.markdown("#### Interactive `val_calib` Threshold Calibration (100% Calibration Split)")
    default_t = (
        {s: profile.global_threshold for s in STRATA_TUPLE}
        if selected_policy == "global"
        else profile.thresholds_by_stratum
    )
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        tau_1 = st.slider(
            "Threshold FST I-II",
            min_value=0.05,
            max_value=0.95,
            value=float(default_t.get("I-II", profile.global_threshold)),
            step=0.05,
            key="slider_tau_I_II",
        )
    with sc2:
        tau_2 = st.slider(
            "Threshold FST III-IV",
            min_value=0.05,
            max_value=0.95,
            value=float(default_t.get("III-IV", profile.global_threshold)),
            step=0.05,
            key="slider_tau_III_IV",
        )
    with sc3:
        tau_3 = st.slider(
            "Threshold FST V-VI",
            min_value=0.05,
            max_value=0.95,
            value=float(default_t.get("V-VI", profile.global_threshold)),
            step=0.05,
            key="slider_tau_V_VI",
        )

    if not val_calib_df.empty:
        live_table, live_fair = compute_live_val_calib_summary(
            val_calib_df,
            prob_col=prob_col,
            thresholds={"I-II": tau_1, "III-IV": tau_2, "V-VI": tau_3},
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("val_calib EOD", f"{live_fair['eod']:.3f}")
        m2.metric("val_calib delta_FPR", f"{live_fair['delta_fpr']:.3f}")
        m3.metric("val_calib Equalized Odds Gap", f"{live_fair['equalized_odds_gap']:.3f}")
        st.dataframe(live_table, use_container_width=True, hide_index=True)

    st.markdown("#### Locked Held-Out & External `PAD-UFES-20` Scorecards")
    subset_keys = [
        k for k in scorecard.track_a_metrics if k.startswith(f"{selected_model}:{selected_policy}:")
    ]
    for key in subset_keys:
        card = scorecard.track_a_metrics[key]
        st.markdown(
            f"**{card.dataset_subset}** — EOD: `{_fmt_metric(card.eod)}`, "
            f"delta_FPR: `{_fmt_metric(card.delta_fpr)}`, "
            f"Equalized Odds Gap: `{_fmt_metric(card.equalized_odds_gap)}`"
        )
        rows = [
            {
                "Stratum": st_name,
                "n": rec.n,
                "n_pos": rec.n_pos,
                "TPR": _fmt_metric(rec.tpr),
                "TPR Clopper CI": _fmt_ci(rec.tpr_clopper_ci),
                "TPR Boot CI": _fmt_ci(rec.tpr_boot_ci),
                "FPR": _fmt_metric(rec.fpr),
                "FPR Clopper CI": _fmt_ci(rec.fpr_clopper_ci),
                "FPR Boot CI": _fmt_ci(rec.fpr_boot_ci),
            }
            for st_name, rec in card.strata.items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    ack_key = f"{selected_model}:{selected_policy}"
    if ack_key in scorecard.ack_sensitivity:
        st.caption(
            f"Excluded Precancerous `ACK` Positive-Call Sensitivity (`n=730` subset): "
            f"`{scorecard.ack_sensitivity[ack_key]:.3f}`"
        )

    if scorecard.pad_qualitative_fst_v_vi:
        with st.expander("Qualitative PAD-UFES-20 FST V-VI Cases (Small-N Inspection Only)"):
            st.dataframe(
                pd.DataFrame(scorecard.pad_qualitative_fst_v_vi),
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("#### Clinical Audit Gallery (Cached Probabilities & Grad-CAM Overlays)")
    clinical_gallery = gallery_df.loc[gallery_df["modality"] == "clinical_photo"].copy()
    if clinical_gallery.empty:
        st.info("No Track A gallery images exported.")
        return

    sample_ids = clinical_gallery["sample_id"].astype(str).tolist()
    chosen_id = st.selectbox("Clinical Sample", options=sample_ids, key="track_a_sample")
    sample_row = clinical_gallery.loc[clinical_gallery["sample_id"] == chosen_id].iloc[0]

    st.write(
        f"Dataset: `{sample_row['dataset_id']}` | Diagnosis: `{sample_row['diagnostic_raw']}` | "
        f"FST: `{sample_row['fst_stratum']}` | y_true: `{sample_row['y_true']}` | "
        f"Baseline P(Mal): `{float(sample_row['baseline_prob']):.3f}` | "
        f"Variant P(Mal): `{float(sample_row['variant_prob']):.3f}`"
    )
    im1, im2, im3 = st.columns(3)
    for col_ui, title, rel_col in [
        (im1, "Clinical Input (224x224)", "image_relpath"),
        (im2, "Baseline Grad-CAM", "baseline_gradcam_relpath"),
        (im3, "Augmented Grad-CAM", "variant_gradcam_relpath"),
    ]:
        img_path = artifacts_dir / str(sample_row[rel_col])
        with col_ui:
            if img_path.is_file():
                st.image(str(img_path), caption=title, use_container_width=True)
            else:
                st.caption(f"Missing preview: {rel_col}")
