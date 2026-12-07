"""Standalone single-process Streamlit auditing workbench entry point."""

import streamlit as st
import torch
from pydantic import ValidationError

from app.artifact_loader import get_artifacts_dir, load_bundle_metadata
from app.components.tab_clinical_fairness import render_clinical_fairness_tab
from app.components.tab_dermoscopic_shortcuts import render_dermoscopic_shortcuts_tab

torch.set_num_threads(2)


def main() -> None:
    """Render two-tab modality-isolated dermatology fairness and shortcut workbench."""
    st.set_page_config(
        page_title="Dermatology AI Fairness & Shortcut Auditing Workbench",
        layout="wide",
    )
    st.title("Dermatology AI Fairness & Counterfactual Auditing Workbench")
    st.warning(
        "Non-Clinical Research Tool Only: Intended strictly for academic fairness and shortcut "
        "auditing. Prohibited from clinical diagnosis, medical screening, or patient triage."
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
            "Clinical Skin-Tone Fairness — Track A",
            "Dermoscopic Shortcut Audit — Track B",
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
