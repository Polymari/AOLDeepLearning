"""Standalone single-process Streamlit auditing workbench entry point."""

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import streamlit as st  # noqa: E402
import torch  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from app.artifact_loader import get_artifacts_dir, load_bundle_metadata  # noqa: E402
from app.components.tab_clinical_fairness import render_clinical_fairness_tab  # noqa: E402
from app.components.tab_dermoscopic_shortcuts import (  # noqa: E402
    render_dermoscopic_shortcuts_tab,
)

torch.set_num_threads(2)


def main() -> None:
    """Render two-tab modality-isolated dermatology fairness and shortcut workbench."""
    st.set_page_config(
        page_title="Dermatology AI Fairness & Shortcut Auditing Workbench",
        layout="wide",
    )
    st.title("Dermatology AI Fairness & Counterfactual Auditing Workbench")
    st.caption(
        "An academic auditing tool that checks (1) whether skin-lesion classifiers miss more "
        "cancers on darker skin tones, and (2) whether microscope classifiers cheat by reading "
        "surgical rulers instead of the lesion itself."
    )
    st.warning(
        "**Non-Clinical Research Tool Only:** Strictly for academic fairness and explainability "
        "auditing. Not intended or validated for clinical diagnosis, screening, or patient care."
    )

    with st.expander("How to read this workbench (Quick Guide)", expanded=False):
        st.markdown(
            """
* **Why two separate tabs?** Clinical smartphone/atlas photos (**Track A**) and zoomed-in
  dermatoscope microscope scans (**Track B**) look completely different, so each domain stays
  isolated in its own tab with its own models.
* **Cancer Detection Rate (`TPR` / Sensitivity):** Share of true malignant lesions correctly
  flagged. Missing cancers here is more dangerous than a false alarm.
* **False Alarm Rate (`FPR`):** Share of benign (harmless) lesions mistakenly flagged.
* **Detection Gap (`EOD`) & Equalized Odds Gap:** How unequal the model is between the
  best-served and worst-served skin-tone groups. **Closer to `0.000` is fairer.**
* **Grad-CAM Heatmap:** Red and yellow highlights show which image pixels most influenced the
  model's malignancy score.
            """
        )

    artifacts_dir = get_artifacts_dir()
    try:
        splits, bundle, scorecard, gallery_df, val_calib_df = load_bundle_metadata(
            str(artifacts_dir)
        )
    except (FileNotFoundError, ValidationError, ValueError) as exc:
        st.error(f"Failed to load frozen artifacts from '{artifacts_dir}': {exc}")
        st.stop()
        return

    tab1, tab2 = st.tabs(
        [
            "Tab 1: Skin-Tone Fairness (Clinical Photos)",
            "Tab 2: Ruler Shortcut Audit (Dermoscopy)",
        ]
    )
    with tab1:
        render_clinical_fairness_tab(artifacts_dir, splits, scorecard, gallery_df, val_calib_df)
    with tab2:
        render_dermoscopic_shortcuts_tab(artifacts_dir, splits, bundle, scorecard, gallery_df)

    st.divider()
    st.caption(
        "Attribution: CleanPatrick / Fitzpatrick17k (CC BY-NC-SA 3.0; HF cc-by-nc-4.0) | "
        "PAD-UFES-20 (CC BY 4.0) | ISIC 2018 (CC BY-NC) | "
        "CreativeML Open RAIL-M (SD v1-4 synthesis)"
    )


if __name__ == "__main__":
    main()
