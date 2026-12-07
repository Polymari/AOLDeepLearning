"""Streamlit AppTest smoke suite supporting CI fixtures and external AUDIT_ARTIFACTS_DIR."""

import hashlib
import os
import shutil
import sys
from pathlib import Path

import pytest
import timm
from safetensors.torch import save_file
from streamlit.testing.v1 import AppTest

from src.contracts.schemas import ModelBundleManifest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture()
def resolved_artifacts_dir(tmp_path: Path) -> Path:
    """Use AUDIT_ARTIFACTS_DIR when set, else materialize CI fixtures with dummy weights."""
    ext_dir = os.getenv("AUDIT_ARTIFACTS_DIR")
    if ext_dir:
        return Path(ext_dir)

    target = tmp_path / "fixtures_runtime"
    shutil.copytree(FIXTURES_DIR, target)
    ckpt_dir = target / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    manifest = ModelBundleManifest.model_validate_json(
        (target / "models_manifest.json").read_text(encoding="utf-8")
    )
    updated_models = {}
    for mid, entry in manifest.models.items():
        ckpt_path = target / entry.checkpoint_relpath
        if not ckpt_path.is_file():
            model = timm.create_model(entry.backbone, pretrained=False, num_classes=2)
            state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            save_file(state, str(ckpt_path))
        updated_models[mid] = entry.model_copy(update={"sha256": _sha256(ckpt_path)})

    updated_bundle = ModelBundleManifest(models=updated_models)
    (target / "models_manifest.json").write_text(
        updated_bundle.model_dump_json(indent=2), encoding="utf-8"
    )
    return target


def test_streamlit_app_renders_cleanly_and_isolates_imports(
    resolved_artifacts_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUDIT_ARTIFACTS_DIR", str(resolved_artifacts_dir))

    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception

    # Ensure UI runtime excludes heavyweight batch/server dependencies
    for forbidden in ("diffusers", "guided_diffusion", "fastapi"):
        assert forbidden not in sys.modules

    # Exercise Tab 1 threshold slider if Track A metrics are active
    sliders = [s for s in at.slider if s.key == "slider_tau_V_VI"]
    if sliders:
        sliders[0].set_value(0.35).run()
        assert not at.exception

    # Exercise Tab 2 synthetic ruler toggle when Track B checkpoints are loaded,
    # otherwise verify track_a_only pending-artifacts warning banner is shown.
    toggles = [cb for cb in at.checkbox if cb.key == "track_b_apply_ruler"]
    if toggles:
        base_metrics = {m.label: m.value for m in at.metric}
        toggles[0].set_value(True).run()
        assert not at.exception
        updated_metrics = {m.label: m.value for m in at.metric}
        assert any("P(Malignant)" in k for k in updated_metrics)
        assert base_metrics != {}
    else:
        assert any("track_a_only" in w.value for w in at.warning)
