"""Unit tests for Colab runner fallback provisioning, session reuse, and keep-alive."""

from pathlib import Path

import pytest

from offline_ml import colab_runner, wait_for_colab_gpu


def test_provision_or_reuse_selects_first_available(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def _fake_stream(
        cmd: list[str], print_prefix: str = "", timeout_sec: int | None = None
    ) -> tuple[int, str]:
        calls.append(list(cmd))
        if cmd[:2] == ["colab", "sessions"]:
            return (0, "[colab] No active sessions found on server.")
        if cmd[:2] == ["colab", "new"] and "A100" in cmd:
            return (1, "503 Service Unavailable")
        return (0, "READY")

    monkeypatch.setattr(colab_runner, "_run_local_stream", _fake_stream)
    chosen = colab_runner.provision_or_reuse("test-sess", ["A100", "G4"])
    assert chosen == "G4"
    assert any(c == ["colab", "status", "-s", "test-sess"] for c in calls)


def test_provision_or_reuse_attaches_to_existing_session(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def _fake_stream(
        cmd: list[str], print_prefix: str = "", timeout_sec: int | None = None
    ) -> tuple[int, str]:
        calls.append(list(cmd))
        if cmd[:2] == ["colab", "sessions"]:
            return (0, "[test-sess] gpu-a100-abc | Hardware: A100")
        return (0, "ok")

    monkeypatch.setattr(colab_runner, "_run_local_stream", _fake_stream)
    chosen_reuse = colab_runner.provision_or_reuse("test-sess", ["A100", "G4"])
    assert chosen_reuse == "EXISTING"
    assert not any(c[:2] == ["colab", "new"] for c in calls)


def test_run_colab_track_a_preserves_session_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "pipeline.yaml").write_text("seed: 42\n", encoding="utf-8")

    commands: list[list[str]] = []

    def _fake_stream(
        cmd: list[str], print_prefix: str = "", timeout_sec: int | None = None
    ) -> tuple[int, str]:
        commands.append(list(cmd))
        if cmd[:2] == ["colab", "sessions"]:
            return (0, "[colab] No active sessions")
        if cmd[:2] == ["colab", "exec"]:
            return (1, "boom")
        return (0, "ok")

    monkeypatch.setattr(colab_runner, "_run_local_stream", _fake_stream)
    monkeypatch.setattr(colab_runner, "get_token", lambda: "hf_dummy")

    with pytest.raises(RuntimeError, match="Remote execution failed"):
        colab_runner.run_colab_track_a(
            session="keep-sess",
            gpu_order=["A100"],
            artifacts_dir=tmp_path / "artifacts",
            repo_root=tmp_path,
            stop_when_done=True,
        )

    assert not any(c[:2] == ["colab", "stop"] for c in commands)


def test_wait_for_gpu_session_retries_across_rounds(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[str] = []

    def _fake_stream(
        cmd: list[str], print_prefix: str = "", timeout_sec: int | None = None
    ) -> tuple[int, str]:
        if cmd[:2] == ["colab", "new"]:
            gpu = cmd[cmd.index("--gpu") + 1]
            attempts.append(gpu)
            # Fail first 2 tries (A100, G4), succeed on 3rd try (A100 in round 2)
            return (0, "READY") if len(attempts) >= 3 else (124, "timeout")
        return (0, "ok")

    monkeypatch.setattr(wait_for_colab_gpu, "_find_existing_session", lambda _s: False)
    monkeypatch.setattr(wait_for_colab_gpu, "_run_local_stream", _fake_stream)
    monkeypatch.setattr(wait_for_colab_gpu.time, "sleep", lambda _s: None)

    assigned = wait_for_colab_gpu.wait_for_gpu_session(
        session="retry-sess",
        gpu_order=["A100", "G4"],
        per_try_timeout_sec=5,
        cooldown_sec=0,
        max_rounds=3,
    )
    assert assigned == "A100"
    assert attempts == ["A100", "G4", "A100"]
