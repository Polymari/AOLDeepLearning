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
    st.subheader("Dermoscopic Shortcut Audit — Track B")
    if scorecard.track_b_metrics is None:
        st.warning(
            "Track B dermoscopic artifacts are pending (`--mode track_a_only`). "
            "Run Phase 4 offline Track B workers and `merge_artifacts.py --mode full` to enable."
        )
        return

    st.caption(f"Active Counterfactual Engine Mode: `{splits.track_b_cf_mode.value}`")
    score_rows = [
        {
            "Model": mid,
            "CF Mode": card.cf_mode.value,
            "Clean Acc": round(card.clean_acc, 3),
            "Synthetic Ruler Acc": round(card.synthetic_ruler_acc, 3),
            "delta_Acc (pair)": round(card.delta_acc_pair, 3),
            "delta_FPR (ruler)": round(card.delta_fpr_ruler, 3),
            "Real Ruler TPR Gap": round(card.real_ruler_tpr_gap, 3),
            "Real Ruler FPR Gap": round(card.real_ruler_fpr_gap, 3),
            "OOD Ink Probe Drop": round(card.ood_distractor_acc_drop, 3),
            "CF Flip Rate": round(card.cf_flip_rate, 3),
            "CF L1": round(card.cf_l1, 3),
            "CF LPIPS": round(card.cf_lpips, 3),
        }
        for mid, card in scorecard.track_b_metrics.items()
    ]
    st.dataframe(pd.DataFrame(score_rows), use_container_width=True, hide_index=True)

    isic_gallery = gallery_df.loc[gallery_df["modality"] == "dermoscopic"].copy()
    if isic_gallery.empty:
        st.info("No Track B gallery images exported.")
        return

    sample_ids = isic_gallery["sample_id"].astype(str).tolist()
    chosen_id = st.selectbox("ISIC Audit Case", options=sample_ids, key="track_b_sample")
    sample_row = isic_gallery.loc[isic_gallery["sample_id"] == chosen_id].iloc[0]

    st.write(
        f"Diagnosis: `{sample_row['diagnostic_raw']}` | "
        f"Has Real Ruler: `{sample_row['has_ruler_shortcut']}` | "
        f"y_true: `{sample_row['y_true']}` | "
        f"Baseline P(Mal): `{float(sample_row['baseline_prob']):.3f}` | "
        f"Debiased P(Mal): `{float(sample_row['variant_prob']):.3f}`"
    )

    c1, c2, c3, c4 = st.columns(4)
    for ui_col, title, rel_col in [
        (c1, "ISIC Input", "image_relpath"),
        (c2, "Baseline Grad-CAM", "baseline_gradcam_relpath"),
        (c3, "Counterfactual Edit", "fastdime_cf_relpath"),
        (c4, "Difference Map", "fastdime_diff_relpath"),
    ]:
        rel = sample_row.get(rel_col)
        with ui_col:
            if rel and (artifacts_dir / str(rel)).is_file():
                st.image(str(artifacts_dir / str(rel)), caption=title, use_container_width=True)
            else:
                st.caption(f"N/A ({title})")

    st.markdown("#### Interactive Discrete Synthetic Ruler Probe (Live Single-Model CPU)")
    derm_models = [
        mid for mid, entry in bundle.models.items() if entry.modality == Modality.DERMOSCOPIC
    ]
    if not derm_models:
        st.info("No dermoscopic checkpoints registered in models_manifest.json.")
        return

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        active_model = st.selectbox("Active ISIC Model", options=derm_models, key="track_b_model")
    with p2:
        apply_ruler = st.checkbox("Apply Synthetic Ruler", value=False, key="track_b_apply_ruler")
    with p3:
        ruler_pos = st.selectbox("Corner", options=list(ALLOWED_POSITIONS), key="track_b_pos")
    with p4:
        ruler_scale = st.select_slider("Scale", options=list(ALLOWED_SCALES), key="track_b_scale")

    prob_mal, perturbed_rgb, overlay_u8 = run_cached_ruler_inference(
        artifacts_dir_str=str(artifacts_dir),
        image_relpath=str(sample_row["image_relpath"]),
        model_id=active_model,
        apply_ruler=apply_ruler,
        position=ruler_pos,
        scale=float(ruler_scale),
    )
    st.metric(f"{active_model} P(Malignant)", f"{prob_mal:.4f}")
    out_c1, out_c2 = st.columns(2)
    with out_c1:
        st.image(perturbed_rgb, caption="Evaluated Input", use_container_width=True)
    with out_c2:
        st.image(overlay_u8, caption="Live Single-Model Grad-CAM", use_container_width=True)
