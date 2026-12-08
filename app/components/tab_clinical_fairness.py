"""Tab 1: Clinical Skin-Tone Fairness (Track A) with live full-val_calib slider math."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.common.metrics import compute_binary_metrics, compute_subgroup_fairness
from src.contracts.schemas import EvaluationScorecard, SplitManifest

STRATA_TUPLE = ("I-II", "III-IV", "V-VI")
STRATA_LABELS = {
    "I-II": "FST I-II (Light skin)",
    "III-IV": "FST III-IV (Medium skin)",
    "V-VI": "FST V-VI (Dark skin)",
    "III-VI": "FST III-VI (Medium to Dark pooled)",
}
MODEL_LABELS = {
    "track_a_baseline": "Standard Baseline Classifier",
    "track_a_augmented": "Fairness-Adjusted Classifier (Reweighted / Augmented)",
}
POLICY_LABELS = {
    "per_fst": "Skin-Tone-Calibrated Cutoffs (Per-FST)",
    "global": "Single Cutoff Across All Skin Tones (Global)",
}
SUBSET_DESCRIPTIONS = {
    "cleanpatrick_test": (
        "CleanPatrick Held-Out Test Split (Deduplicated Fitzpatrick17k)",
        "Primary skin-tone benchmark evaluated on unseen clinical images with duplicate clusters "
        "and labeling errors removed.",
    ),
    "pad_all_images": (
        "PAD-UFES-20 External Smartphone Clinic Photos — All Images",
        "Tests generalization to real clinic smartphone photos. Rows with missing skin-tone labels "
        "use the single global cutoff for overall metrics and are excluded from FST group rates.",
    ),
    "pad_biopsy_proven": (
        "PAD-UFES-20 External Clinic — Biopsy-Confirmed Subset Only",
        "Shows why missing skin-tone labels bias results: un-biopsied spots are mostly benign "
        "and often lack FST labels, raising false-positive rates in the biopsy-only subset.",
    ),
}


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
                "Skin-Tone Group": STRATA_LABELS.get(stratum, stratum),
                "Cases (n)": int(len(sub)),
                "Decision Cutoff": f"{tau:.2f}",
                "Cancer Detection Rate (TPR)": _fmt_metric(metrics["tpr"]),
                "False Alarm Rate (FPR)": _fmt_metric(metrics["fpr"]),
                "Accuracy": _fmt_metric(metrics["accuracy"]),
            }
        )

    fairness = compute_subgroup_fairness(stratum_dict, strata_order=STRATA_TUPLE)
    return pd.DataFrame(rows), fairness


def _fmt_metric(val: float) -> str:
    return "N/A" if not np.isfinite(val) else f"{val:.3f}"


def _fmt_ci(ci: list[float]) -> str:
    if len(ci) != 2 or not (np.isfinite(ci[0]) and np.isfinite(ci[1])):
        return "N/A"
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def render_clinical_fairness_tab(
    artifacts_dir: Path,
    splits: SplitManifest,
    scorecard: EvaluationScorecard,
    gallery_df: pd.DataFrame,
    val_calib_df: pd.DataFrame,
) -> None:
    """Render Tab 1 (CleanPatrick + PAD-UFES-20 clinical auditing and sliders)."""
    st.subheader("Clinical Skin-Tone Fairness Audit (Track A)")
    st.markdown(
        "Clinical skin-lesion models trained primarily on lighter skin often miss more cancers on "
        "darker skin tones (**Fitzpatrick Skin Types V–VI**). Compare the **Standard Baseline** "
        "against our **Fairness-Adjusted** classifier below, and test how adjusting decision "
        "cutoffs affects detection equity."
    )

    if not splits.track_a_enabled or not scorecard.track_a_metrics:
        st.info("Track A Clinical Fairness pipeline is disabled or has not yet produced metrics.")
        return

    available_models = sorted(scorecard.threshold_profiles.keys())
    col_ctrl1, col_ctrl2 = st.columns(2)
    with col_ctrl1:
        selected_model = st.selectbox(
            "1. Choose Classifier to Inspect",
            options=available_models,
            index=min(len(available_models) - 1, 1),
            format_func=lambda m: MODEL_LABELS.get(m, m),
            key="track_a_model",
        )
    with col_ctrl2:
        selected_policy = st.selectbox(
            "2. Choose Decision Threshold Strategy",
            options=["per_fst", "global"],
            format_func=lambda p: POLICY_LABELS.get(p, p),
            help=(
                "Global uses one probability cutoff for everyone; Per-FST tunes a separate cutoff "
                "for each skin-tone group on the validation set to equalize cancer detection rates."
            ),
            key="track_a_policy",
        )

    profile = scorecard.threshold_profiles[selected_model]
    prob_col = "baseline_prob" if selected_model == "track_a_baseline" else "variant_prob"

    st.divider()
    st.markdown("### Interactive Threshold Explorer (`val_calib` Validation Set)")
    st.caption(
        f"Any score at or above a group's **cutoff** is flagged as suspected malignancy. "
        f"Lowering the cutoff catches more cancers (higher TPR) at the cost of more false alarms "
        f"(higher FPR). Sliders recompute live across all {len(val_calib_df)} calibration cases."
    )

    default_t = (
        {s: profile.global_threshold for s in STRATA_TUPLE}
        if selected_policy == "global"
        else profile.thresholds_by_stratum
    )
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        tau_1 = st.slider(
            "Cutoff for Light Skin (FST I–II)",
            min_value=0.05,
            max_value=0.95,
            value=float(default_t.get("I-II", profile.global_threshold)),
            step=0.05,
            key="slider_tau_I_II",
        )
    with sc2:
        tau_2 = st.slider(
            "Cutoff for Medium Skin (FST III–IV)",
            min_value=0.05,
            max_value=0.95,
            value=float(default_t.get("III-IV", profile.global_threshold)),
            step=0.05,
            key="slider_tau_III_IV",
        )
    with sc3:
        tau_3 = st.slider(
            "Cutoff for Dark Skin (FST V–VI)",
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
        m1.metric(
            "Cancer Detection Gap (EOD)",
            _fmt_metric(live_fair["eod"]),
            help="Max TPR minus Min TPR across skin tones. Lower means fewer missed-cancer gaps.",
        )
        m2.metric(
            "False Alarm Gap (delta_FPR)",
            _fmt_metric(live_fair["delta_fpr"]),
            help="Max FPR minus Min FPR across skin tones. Lower means fewer unequal false alarms.",
        )
        m3.metric(
            "Overall Disparity (Equalized Odds Gap)",
            _fmt_metric(live_fair["equalized_odds_gap"]),
            help="Worst of Detection Gap and False Alarm Gap. Ideal fairness = 0.000.",
        )
        st.dataframe(live_table, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Held-Out Test & External Clinic Results (Locked)")
    st.caption(
        "These numbers are fixed evaluations on completely unseen test images using the model's "
        "calibrated cutoffs above—sliders do not alter locked test results."
    )

    subset_keys = [
        k for k in scorecard.track_a_metrics if k.startswith(f"{selected_model}:{selected_policy}:")
    ]
    for key in subset_keys:
        card = scorecard.track_a_metrics[key]
        title, subtitle = SUBSET_DESCRIPTIONS.get(card.dataset_subset, (card.dataset_subset, ""))
        st.markdown(f"**{title}**")
        if subtitle:
            st.caption(subtitle)

        g1, g2, g3 = st.columns(3)
        g1.metric("Detection Gap (EOD)", _fmt_metric(card.eod))
        g2.metric("False Alarm Gap (delta_FPR)", _fmt_metric(card.delta_fpr))
        g3.metric("Equalized Odds Gap", _fmt_metric(card.equalized_odds_gap))

        rows = [
            {
                "Skin-Tone Group": STRATA_LABELS.get(st_name, st_name),
                "Total Cases": rec.n,
                "Cancers": rec.n_pos,
                "Cancers Caught (TPR)": _fmt_metric(rec.tpr),
                "TPR 95% Exact CI": _fmt_ci(rec.tpr_clopper_ci),
                "TPR 95% Cluster CI": _fmt_ci(rec.tpr_boot_ci),
                "False Alarms (FPR)": _fmt_metric(rec.fpr),
                "FPR 95% Exact CI": _fmt_ci(rec.fpr_clopper_ci),
            }
            for st_name, rec in card.strata.items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    ack_key = f"{selected_model}:{selected_policy}"
    if ack_key in scorecard.ack_sensitivity:
        st.info(
            f"**Precancerous Lesion Check (`PAD-UFES-20` `ACK`, n=730):** Actinic Keratosis is "
            f"precancerous rather than benign or invasive cancer, so it is kept outside the binary "
            f"scorecard above. Under this configuration, the model flags "
            f"**{scorecard.ack_sensitivity[ack_key]:.1%}** of `ACK` lesions as positive."
        )

    if scorecard.pad_qualitative_fst_v_vi:
        n_vvi = len(scorecard.pad_qualitative_fst_v_vi)
        with st.expander(
            f"Individual Dark-Skin Cases in PAD-UFES-20 (n={n_vvi} qualitative check)"
        ):
            st.caption(
                "PAD-UFES-20 has too few FST V–VI samples for standalone headline percentages, so "
                "each individual case is shown here for qualitative review."
            )
            qual_df = pd.DataFrame(scorecard.pad_qualitative_fst_v_vi).rename(
                columns={
                    "sample_id": "Case ID",
                    "diagnostic_raw": "Diagnosis",
                    "fst_raw": "Raw FST",
                    "biopsed": "Biopsied?",
                    "y_true": "True Malignancy (1=Cancer)",
                    "baseline_prob": "Baseline P(Cancer)",
                    "variant_prob": "Adjusted P(Cancer)",
                }
            )
            st.dataframe(qual_df, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Case-by-Case Visual Inspector (What Is the AI Looking At?)")
    st.caption(
        "Pick any held-out patient photo below. Warm red/yellow regions on the **Grad-CAM** maps "
        "highlight the pixels pushing each model toward predicting malignancy."
    )

    clinical_gallery = gallery_df.loc[gallery_df["modality"] == "clinical_photo"].copy()
    if clinical_gallery.empty:
        st.info("No Track A gallery images exported.")
        return

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        ds_opts = ["All Datasets"] + sorted(clinical_gallery["dataset_id"].unique().tolist())
        chosen_ds = st.selectbox("Filter by Dataset", options=ds_opts, key="track_a_ds_filter")
    with f_col2:
        avail_fst = set(clinical_gallery["fst_stratum"])
        fst_opts = ["All Skin Tones"] + [s for s in STRATA_TUPLE if s in avail_fst]
        chosen_fst = st.selectbox("Filter by Skin Tone", options=fst_opts, key="track_a_fst_filter")

    filtered = clinical_gallery
    if chosen_ds != "All Datasets":
        filtered = filtered.loc[filtered["dataset_id"] == chosen_ds]
    if chosen_fst != "All Skin Tones":
        filtered = filtered.loc[filtered["fst_stratum"] == chosen_fst]
    if filtered.empty:
        st.info("No cached gallery samples match those filters.")
        return

    sample_ids = filtered["sample_id"].astype(str).tolist()
    labels_by_id = {
        str(r["sample_id"]): (
            f"{r['sample_id']} — {r['diagnostic_raw']} | "
            f"{'Cancer' if r['y_true'] == 1 else 'Benign'} | FST {r['fst_stratum']}"
        )
        for _, r in filtered.iterrows()
    }
    chosen_id = st.selectbox(
        "Select Patient Case",
        options=sample_ids,
        format_func=lambda sid: labels_by_id.get(sid, sid),
        key="track_a_sample",
    )
    sample_row = filtered.loc[filtered["sample_id"] == chosen_id].iloc[0]

    true_label = "Confirmed Malignant (Cancer)" if sample_row["y_true"] == 1 else "Benign"
    base_p = float(sample_row["baseline_prob"])
    var_p = float(sample_row["variant_prob"])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Ground Truth", true_label)
    fst_ds = f"FST {sample_row['fst_stratum']} ({sample_row['dataset_id']})"
    k2.metric("Skin Tone & Dataset", fst_ds)
    k3.metric("Baseline Cancer Score", f"{base_p:.1%}")
    k4.metric("Adjusted Cancer Score", f"{var_p:.1%}", delta=f"{(var_p - base_p):+.1%}")

    im1, im2, im3 = st.columns(3)
    panels = [
        (
            im1,
            "Original Clinical Photo (224x224)",
            f"Diagnosis: {sample_row['diagnostic_raw']}",
            "image_relpath",
        ),
        (
            im2,
            "Where Standard Baseline Looks",
            "Red/yellow = pixels driving baseline score",
            "baseline_gradcam_relpath",
        ),
        (
            im3,
            "Where Fairness-Adjusted Model Looks",
            "Red/yellow = pixels driving adjusted score",
            "variant_gradcam_relpath",
        ),
    ]
    for col_ui, title, caption, rel_col in panels:
        img_path = artifacts_dir / str(sample_row[rel_col])
        with col_ui:
            st.markdown(f"**{title}**")
            if img_path.is_file():
                st.image(str(img_path), caption=caption, use_container_width=True)
            else:
                st.caption(f"Missing preview: {rel_col}")
