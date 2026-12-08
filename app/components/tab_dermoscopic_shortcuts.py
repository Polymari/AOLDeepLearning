"""Tab 2: Dermoscopic Shortcut Audit (Track B) with cached counterfactuals and discrete ruler."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from app.artifact_loader import load_verified_model
from src.common.explainability import compute_gradcam
from src.common.ruler_perturb import apply_synthetic_ruler
from src.common.transforms import get_base_resize_transform, get_tensor_norm_transform
from src.contracts.schemas import EvaluationScorecard, Modality, ModelBundleManifest, SplitManifest

ALLOWED_POSITIONS = ("bottom_right", "bottom_left", "top_right", "top_left")
ALLOWED_SCALES = (0.20, 0.35, 0.50, 0.65)
MODEL_LABELS = {
    "track_b_baseline": "Standard ISIC Model (Prone to Ruler Shortcuts)",
    "track_b_debiased": "Shortcut-Debiased ISIC Model (Trained with Random Rulers)",
}
POS_LABELS = {
    "bottom_right": "Bottom Right",
    "bottom_left": "Bottom Left",
    "top_right": "Top Right",
    "top_left": "Top Left",
}


@st.cache_data(show_spinner=False)
def run_cached_ruler_inference(
    artifacts_dir_str: str,
    image_relpath: str,
    model_id: str,
    apply_ruler: bool,
    position: str,
    scale: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run deterministic single-model CPU inference + Grad-CAM for one discrete ruler tuple."""
    img_path = Path(artifacts_dir_str) / image_relpath
    with Image.open(img_path) as img:
        resized = get_base_resize_transform(224, crop_mode="resize_only")(img.convert("RGB"))
    rgb_u8 = np.asarray(resized, dtype=np.uint8)

    if apply_ruler:
        rgb_u8 = apply_synthetic_ruler(
            rgb_u8,
            seed=42,
            position=position,  # type: ignore[arg-type]
            scale=float(scale),
            randomized=False,
        )

    model = load_verified_model(artifacts_dir_str, model_id, Modality.DERMOSCOPIC.value)
    tensor = get_tensor_norm_transform()(Image.fromarray(rgb_u8)).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        prob_mal = float(torch.softmax(logits, dim=-1)[0, 1].item())

    heatmap = compute_gradcam(model, tensor, target_class=1)
    heat_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    rgb_map = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay_u8 = np.clip(0.58 * rgb_u8 + 0.42 * rgb_map, 0, 255).astype(np.uint8)
    return prob_mal, rgb_u8, overlay_u8


def render_dermoscopic_shortcuts_tab(
    artifacts_dir: Path,
    splits: SplitManifest,
    bundle: ModelBundleManifest,
    scorecard: EvaluationScorecard,
    gallery_df: pd.DataFrame,
) -> None:
    """Render Tab 2 (`ISIC 2018` counterfactuals, scorecards, and discrete synthetic ruler)."""
    st.subheader("Dermoscopic Surgical-Ruler Shortcut Audit (Track B)")
    st.markdown(
        "In clinical dermoscopy (`ISIC 2018`), doctors often place a millimeter ruler or ink "
        "marker next to suspicious lesions. A classifier can mistakenly learn **'ruler = cancer'** "
        "instead of analyzing the lesion itself. This tab tests what happens when that ruler is "
        "erased (**Counterfactual Edit**) or added synthetically (**Live Probe**)."
    )

    if scorecard.track_b_metrics is None:
        st.warning(
            "Track B dermoscopic artifacts are pending (`--mode track_a_only`). "
            "Run Phase 4 offline Track B workers and `merge_artifacts.py --mode full` to enable "
            "counterfactual comparisons and the live synthetic ruler stress test."
        )
        return

    engine_desc = (
        "FastDiME_Med Masked Diffusion Counterfactuals"
        if splits.track_b_cf_mode.value == "fastdime_med"
        else "OpenCV Telea Ruler-Inpainting Fallback"
    )
    st.info(f"**Counterfactual Generator Used:** {engine_desc} (`{splits.track_b_cf_mode.value}`)")

    st.markdown("### Held-Out Shortcut Reliance Scorecard (`ISIC 2018`, n=250 audit set)")
    st.caption(
        "Smaller accuracy/FPR drops when adding a synthetic ruler—and fewer prediction flips "
        "when erasing a real ruler—mean the model reads the lesion rather than artifacts."
    )
    score_rows = [
        {
            "Model": MODEL_LABELS.get(mid, mid),
            "Clean Acc": round(card.clean_acc, 3),
            "With Synthetic Ruler Acc": round(card.synthetic_ruler_acc, 3),
            "Acc Drop on Ruler": round(card.delta_acc_pair, 3),
            "False Alarm Jump (Ruler)": round(card.delta_fpr_ruler, 3),
            "Real Ruler TPR Gap": round(card.real_ruler_tpr_gap, 3),
            "Real Ruler FPR Gap": round(card.real_ruler_fpr_gap, 3),
            "Unseen Ink-Circle Drop": round(card.ood_distractor_acc_drop, 3),
            "CF Flip Rate": round(card.cf_flip_rate, 3),
            "CF Edit Size (L1)": round(card.cf_l1, 3),
            "CF Perceptual (LPIPS)": round(card.cf_lpips, 3),
        }
        for mid, card in scorecard.track_b_metrics.items()
    ]
    st.dataframe(pd.DataFrame(score_rows), use_container_width=True, hide_index=True)

    isic_gallery = gallery_df.loc[gallery_df["modality"] == "dermoscopic"].copy()
    if isic_gallery.empty:
        st.info("No Track B gallery images exported.")
        return

    st.divider()
    st.markdown("### Precomputed Counterfactual Audit (What Happens If We Erase the Ruler?)")
    sample_ids = isic_gallery["sample_id"].astype(str).tolist()
    labels_by_id = {
        str(r["sample_id"]): (
            f"{r['sample_id']} — {r['diagnostic_raw']} | "
            f"{'Cancer' if r['y_true'] == 1 else 'Benign'} | "
            f"{'Has Real Ruler' if r['has_ruler_shortcut'] else 'No Ruler'}"
        )
        for _, r in isic_gallery.iterrows()
    }
    chosen_id = st.selectbox(
        "Select Dermoscopic Case",
        options=sample_ids,
        format_func=lambda sid: labels_by_id.get(sid, sid),
        key="track_b_sample",
    )
    sample_row = isic_gallery.loc[isic_gallery["sample_id"] == chosen_id].iloc[0]

    base_p = float(sample_row["baseline_prob"])
    deb_p = float(sample_row["variant_prob"])
    gt_txt = "Cancer" if sample_row["y_true"] == 1 else "Benign"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Diagnosis & Label", f"{sample_row['diagnostic_raw']} ({gt_txt})")
    m2.metric("Real Ruler Present?", "Yes" if sample_row["has_ruler_shortcut"] else "No")
    m3.metric("Standard Baseline Score", f"{base_p:.1%}")
    m4.metric("Debiased Model Score", f"{deb_p:.1%}", delta=f"{(deb_p - base_p):+.1%}")

    c1, c2, c3, c4 = st.columns(4)
    cf_panels = [
        (c1, "1. Original Scan", "Unmodified 224x224 dermoscopy", "image_relpath"),
        (
            c2,
            "2. Baseline Grad-CAM",
            "Notice attention on corners/rulers vs lesion",
            "baseline_gradcam_relpath",
        ),
        (
            c3,
            "3. Ruler Removed (CF)",
            "Minimally edited counterfactual image",
            "fastdime_cf_relpath",
        ),
        (
            c4,
            "4. Difference Map",
            "Bright pixels show exactly what changed",
            "fastdime_diff_relpath",
        ),
    ]
    for ui_col, title, caption, rel_col in cf_panels:
        rel = sample_row.get(rel_col)
        with ui_col:
            st.markdown(f"**{title}**")
            if rel and (artifacts_dir / str(rel)).is_file():
                st.image(str(artifacts_dir / str(rel)), caption=caption, use_container_width=True)
            else:
                st.caption(f"Not available for this sample ({title})")

    st.divider()
    st.markdown("### Live Stress Test: Add a Synthetic Ruler & Watch Model Attention Shift")
    st.caption(
        "Toggle a simulated millimeter ruler onto the lesion above and pick either classifier to "
        "test live on CPU whether its malignancy score jumps when a non-medical ruler appears."
    )
    derm_models = [
        mid for mid, entry in bundle.models.items() if entry.modality == Modality.DERMOSCOPIC
    ]
    if not derm_models:
        st.info("No dermoscopic checkpoints registered in models_manifest.json.")
        return

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        active_model = st.selectbox(
            "Model Under Test",
            options=derm_models,
            format_func=lambda m: MODEL_LABELS.get(m, m),
            key="track_b_model",
        )
    with p2:
        apply_ruler = st.checkbox(
            "Add Synthetic Ruler Overlay", value=False, key="track_b_apply_ruler"
        )
    with p3:
        ruler_pos = st.selectbox(
            "Ruler Corner",
            options=list(ALLOWED_POSITIONS),
            format_func=lambda p: POS_LABELS.get(p, p),
            key="track_b_pos",
        )
    with p4:
        ruler_scale = st.select_slider(
            "Ruler Length (% width)",
            options=list(ALLOWED_SCALES),
            key="track_b_scale",
        )

    clean_prob, _, _ = run_cached_ruler_inference(
        artifacts_dir_str=str(artifacts_dir),
        image_relpath=str(sample_row["image_relpath"]),
        model_id=active_model,
        apply_ruler=False,
        position=ruler_pos,
        scale=float(ruler_scale),
    )
    prob_mal, perturbed_rgb, overlay_u8 = run_cached_ruler_inference(
        artifacts_dir_str=str(artifacts_dir),
        image_relpath=str(sample_row["image_relpath"]),
        model_id=active_model,
        apply_ruler=apply_ruler,
        position=ruler_pos,
        scale=float(ruler_scale),
    )
    model_name = MODEL_LABELS.get(active_model, active_model)
    st.metric(
        f"{model_name} — Cancer Risk Score — P(Malignant)",
        f"{prob_mal:.1%}",
        delta=f"{(prob_mal - clean_prob):+.1%} vs clean scan" if apply_ruler else None,
        help="Compares the score with the synthetic ruler enabled against the clean baseline scan.",
    )
    out_c1, out_c2 = st.columns(2)
    with out_c1:
        st.markdown("**Evaluated Dermoscopic Input**")
        st.image(
            perturbed_rgb,
            caption="With synthetic ruler overlay" if apply_ruler else "Clean scan (no overlay)",
            use_container_width=True,
        )
    with out_c2:
        st.markdown("**Live Single-Model Grad-CAM Attention**")
        st.image(
            overlay_u8,
            caption="Check whether warm highlights move onto the ruler bar",
            use_container_width=True,
        )
