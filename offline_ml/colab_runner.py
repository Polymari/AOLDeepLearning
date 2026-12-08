"""Verbose Google Colab execution runner with UTF-8 streaming, GPU keep-alive, and telemetry."""

import argparse
import os
import subprocess
import tarfile
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import get_token

REPO_URL = "https://github.com/Polymari/AOLDeepLearning.git"

REMOTE_EXEC_SCRIPT = r"""
import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

def print_vm_telemetry(tag: str) -> None:
    print(f"\n[TELEMETRY:{tag}] ---- Hardware & Resource Snapshot ----", flush=True)
    gpu_q = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,utilization.memory,"
            "memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    )
    if gpu_q.returncode == 0:
        print(f"  GPU : {gpu_q.stdout.strip()}", flush=True)
    else:
        print("  GPU : unavailable", flush=True)

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals = {}
        for line in meminfo.read_text().splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                vals[parts[0].strip()] = int(parts[1].strip().split()[0])
        tot_gb = vals.get("MemTotal", 0) / (1024**2)
        avail_gb = vals.get("MemAvailable", 0) / (1024**2)
        used_gb = tot_gb - avail_gb
        print(f"  RAM : {used_gb:.1f}/{tot_gb:.1f} GB | CPUs={os.cpu_count()}", flush=True)

def stream_cmd(label: str, cmd: list[str], extra_env: dict[str, str] | None = None) -> None:
    print(f"\n[STEP:{label}] Running: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["TQDM_MININTERVAL"] = "5"
    if extra_env:
        env.update(extra_env)

    stop_hb = threading.Event()

    def _heartbeat() -> None:
        while not stop_hb.wait(60.0):
            elapsed_m = (time.perf_counter() - t0) / 60.0
            gpu_q = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
            )
            gpu_txt = gpu_q.stdout.strip() if gpu_q.returncode == 0 else "n/a"
            print(f"  [HEARTBEAT:{label}] {elapsed_m:.1f}m | GPU={gpu_txt}", flush=True)

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            print(line.rstrip(), flush=True)
        rc = proc.wait()
    finally:
        stop_hb.set()
        hb_thread.join(timeout=2)

    elapsed = time.perf_counter() - t0
    print(f"[STEP:{label}] Completed in {elapsed:.1f}s (exit={rc})", flush=True)
    print_vm_telemetry(label)
    if rc != 0:
        raise RuntimeError(f"Command failed (exit={rc}): {' '.join(cmd)}")

print_vm_telemetry("VM_BOOT")
repo_dir = Path("/content/AOLDeepLearning")
if not repo_dir.is_dir():
    stream_cmd("GIT_CLONE", ["git", "clone", "__REPO_URL__", str(repo_dir)])
os.chdir(repo_dir)

overlay_tar = Path("/content/code_overlay.tar.gz")
if overlay_tar.is_file():
    print("[SETUP] Extracting local code overlay onto VM...", flush=True)
    with tarfile.open(overlay_tar, "r:gz") as tf:
        tf.extractall(repo_dir, filter="data")

hf_tok = os.environ.get("HF_TOKEN", "")
if hf_tok:
    from huggingface_hub import login
    login(token=hf_tok, add_to_git_credential=False)
    print("[SETUP] Hugging Face token configured cleanly.", flush=True)

stream_cmd("PIP_INSTALL", ["pip", "install", "-r", "environments/track_a_colab.txt", "-q"])
stream_cmd(
    "DOWNLOAD_TRACK_A",
    [
        "python", "-u", "-m", "offline_ml.download_datasets",
        "--config", "configs/pipeline.yaml",
        "--targets", "cleanpatrick", "fitzpatrick", "pad",
    ],
)
for label, mod_name, extra in [
    ("DAY1_SPIKE", "offline_ml.track_a.day1_spike", []),
    ("PREPARE_SPLITS", "offline_ml.track_a.prepare_splits", []),
    ("AUGMENT_DERMDIFF", "offline_ml.track_a.augment_dermdiff", []),
    ("TRAIN_CLASSIFIER", "offline_ml.track_a.train_classifier", []),
    ("CALIBRATE_EVAL", "offline_ml.track_a.calibrate_and_eval", []),
    ("MERGE_ARTIFACTS", "offline_ml.merge_artifacts", ["--mode", "track_a_only"]),
]:
    stream_cmd(
        label,
        [
            "python", "-u", "-m", mod_name,
            *extra,
            "--config", "configs/pipeline.yaml",
            "--artifacts-dir", "artifacts",
        ],
    )

bundle = Path("/content/track_a_artifacts.tar.gz")
skip_parts = {"dermdiff_dataset", "dermdiff_sd_unet"}
with tarfile.open(bundle, "w:gz") as tar:
    for p in (repo_dir / "artifacts").rglob("*"):
        if any(part in skip_parts for part in p.parts):
            continue
        if p.is_file():
            tar.add(p, arcname=p.relative_to(repo_dir / "artifacts"))
print(f"[BUNDLE] Packed {bundle} ({bundle.stat().st_size / (1024**2):.2f} MB)", flush=True)
""".replace("__REPO_URL__", REPO_URL)


def _utf8_env() -> dict[str, str]:
    """Ensure local colab CLI process uses UTF-8 instead of Windows cp1252."""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run_local_stream(
    cmd: Sequence[str],
    print_prefix: str = "",
    timeout_sec: int | None = None,
) -> tuple[int, str]:
    """Run a local subprocess streaming UTF-8 output live with optional timeout."""
    lines: list[str] = []
    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=_utf8_env(),
    )
    assert proc.stdout is not None
    try:

        def _reader() -> None:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                lines.append(line)
                print(f"{print_prefix}{line}", flush=True)

        reader = threading.Thread(target=_reader, daemon=True)
        reader.start()
        rc = proc.wait(timeout=timeout_sec)
        reader.join(timeout=2)
        return rc, "\n".join(lines)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        return (124, "\n".join(lines) + f"\n[TIMEOUT after {timeout_sec}s]")


def _find_existing_session(session: str) -> bool:
    """Return True if `session` already exists cleanly on the Colab server."""
    rc, text = _run_local_stream(["colab", "sessions"], print_prefix="  ")
    return rc == 0 and f"[{session}]" in text


def provision_or_reuse(session: str, gpu_order: Sequence[str], new_timeout_sec: int = 90) -> str:
    """Reuse an already-active `session` or provision one across `gpu_order`."""
    if _find_existing_session(session):
        print(f"[COLAB] Reusing active session '{session}'.", flush=True)
        _run_local_stream(["colab", "status", "-s", session], print_prefix="  ")
        return "EXISTING"

    for gpu in gpu_order:
        print(f"[COLAB] Attempting session '{session}' with GPU={gpu}...", flush=True)
        cmd = ["colab", "new", "-s", session, "--gpu", gpu]
        rc, _ = _run_local_stream(cmd, print_prefix="  ", timeout_sec=new_timeout_sec)
        if rc == 0:
            print(f"[COLAB] Session '{session}' READY on GPU={gpu}.", flush=True)
            _run_local_stream(["colab", "status", "-s", session], print_prefix="  ")
            return gpu
        print(f"[COLAB] GPU={gpu} unavailable (exit={rc}); trying next tier...", flush=True)
    raise RuntimeError(f"Failed to provision Colab VM across GPU candidates: {list(gpu_order)}")


def _create_code_overlay(repo_root: Path, tar_path: Path) -> None:
    """Bundle local source, config, and env files so Colab runs unpushed edits too."""
    dirs_to_include = ("src", "offline_ml", "app", "configs", "environments")
    with tarfile.open(tar_path, "w:gz") as tar:
        for top in dirs_to_include:
            base = repo_root / top
            if not base.is_dir():
                continue
            for item in base.rglob("*"):
                if "__pycache__" in item.parts or item.suffix == ".pyc":
                    continue
                if item.is_file():
                    tar.add(item, arcname=item.relative_to(repo_root))


def run_colab_track_a(
    session: str = "derm-track-a",
    gpu_order: Sequence[str] = ("A100", "G4"),
    artifacts_dir: Path = Path("artifacts"),
    repo_root: Path = Path("."),
    stop_when_done: bool = False,
) -> None:
    """Provision/reuse Colab GPU, stream Track A pipeline, and keep VM alive unless asked."""
    print("=== Colab Account Usage (Pre-Run) ===", flush=True)
    _run_local_stream(["colab", "usage"], print_prefix="  ")

    hf_tok = os.getenv("HF_TOKEN") or (get_token() or "")
    assigned_gpu = provision_or_reuse(session=session, gpu_order=gpu_order)
    succeeded = False

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            overlay_tar = tmp_path / "code_overlay.tar.gz"
            runner_py = tmp_path / "remote_track_a_runner.py"
            _create_code_overlay(repo_root=repo_root, tar_path=overlay_tar)
            runner_py.write_text(REMOTE_EXEC_SCRIPT, encoding="utf-8")

            print("[COLAB] Uploading local code overlay...", flush=True)
            rc_up, _ = _run_local_stream(
                [
                    "colab", "upload", "-s", session,
                    str(overlay_tar), "/content/code_overlay.tar.gz",
                ],
                print_prefix="  ",
            )
            if rc_up != 0:
                raise RuntimeError("Failed to upload code overlay to Colab.")

            print(f"[COLAB] Streaming remote Track A execution ({assigned_gpu})...", flush=True)
            exec_cmd = [
                "colab",
                "exec",
                "-s",
                session,
                "--timeout",
                "0",
            ]
            if hf_tok:
                exec_cmd.extend(["--env", f"HF_TOKEN={hf_tok}"])
            exec_cmd.extend(["-f", str(runner_py)])

            rc_exec, _ = _run_local_stream(exec_cmd)
            if rc_exec != 0:
                raise RuntimeError(f"Remote execution failed with exit={rc_exec}")

            artifacts_dir.mkdir(parents=True, exist_ok=True)
            local_tar = artifacts_dir / "track_a_artifacts.tar.gz"
            print(f"[COLAB] Downloading bundle -> {local_tar}...", flush=True)
            _run_local_stream(
                [
                    "colab",
                    "download",
                    "-s",
                    session,
                    "/content/track_a_artifacts.tar.gz",
                    str(local_tar),
                ],
                print_prefix="  ",
            )
            if not local_tar.is_file():
                raise FileNotFoundError(f"Download missing: {local_tar}")

            with tarfile.open(local_tar, "r:gz") as tar:
                tar.extractall(artifacts_dir, filter="data")
            local_tar.unlink(missing_ok=True)
            succeeded = True
            print(f"[COLAB] Extracted artifacts -> {artifacts_dir.resolve()}", flush=True)
    finally:
        if stop_when_done and succeeded:
            print(f"[COLAB] Stopping session '{session}'...", flush=True)
            _run_local_stream(["colab", "stop", "-s", session], print_prefix="  ")
        else:
            print(
                f"[COLAB] Keeping session '{session}' alive "
                f"(run 'colab stop -s {session}' when finished).",
                flush=True,
            )
        print("=== Colab Account Usage (Post-Run) ===", flush=True)
        _run_local_stream(["colab", "usage"], print_prefix="  ")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verbose Colab GPU runner for Track A.")
    parser.add_argument("--session", default="derm-track-a")
    parser.add_argument("--gpu-order", nargs="+", default=["A100", "G4"])
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--stop-when-done",
        action="store_true",
        help="Stop Colab session after successful download (never stops on error).",
    )
    args = parser.parse_args()
    run_colab_track_a(
        session=args.session,
        gpu_order=args.gpu_order,
        artifacts_dir=args.artifacts_dir,
        stop_when_done=args.stop_when_done,
    )


if __name__ == "__main__":
    main()
