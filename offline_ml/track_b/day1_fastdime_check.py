"""Isolated Python 3.9 Day-1/Day-2 check for FastDiME_Med weights, staging, and overlap.

Strictly decoupled from `src/` and `pydantic`: reads `./artifacts/isic_cf_input.csv`
via Python stdlib `csv` and reports fallback decisions to `day1_spike_report.json`.
"""

import argparse
import csv
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

FASTDIME_REPO_URL = "https://github.com/nina-weng/FastDiME_Med.git"
FASTDIME_GDRIVE_FILE_ID = "1aEE39QoYiNTU8puuIeclLPOWgIOZ-86N"


def read_isic_cf_input(csv_path: Path) -> list[dict[str, str]]:
    """Read `isic_cf_input.csv` rows via Python standard library `csv`."""
    if not csv_path.is_file():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _is_truthy(raw: str) -> bool:
    return raw.strip().lower() in {"true", "1", "yes"}


def stage_fastdime_dataset(
    rows: list[dict[str, str]],
    datasets_root: Path = Path("datasets/isic"),
) -> dict[str, int]:
    """Create empty `train/` folders and populate `test/{shortcuts,non-shortcuts}/`."""
    for split_name in ("train", "test"):
        for cls_name in ("shortcuts", "non-shortcuts"):
            (datasets_root / split_name / cls_name).mkdir(parents=True, exist_ok=True)

    counts = {"shortcuts": 0, "non-shortcuts": 0, "missing_files": 0}
    for row in rows:
        src = Path(row.get("image_relpath", ""))
        if not src.is_file():
            counts["missing_files"] += 1
            continue
        cls_name = "shortcuts" if _is_truthy(row.get("has_ruler_shortcut", "")) else "non-shortcuts"
        dst = datasets_root / "test" / cls_name / f"{row['sample_id']}{src.suffix or '.jpg'}"
        if not dst.exists():
            shutil.copy2(src, dst)
        counts[cls_name] += 1
    return counts


def check_fastdime_split_disjointness(
    rows: list[dict[str, str]],
    fastdime_dir: Path,
) -> tuple[bool, list[str]]:
    """Verify `isic_audit_test` does not overlap FastDiME_Med published train split files."""
    if not rows:
        return True, []

    audit_ids = {row["sample_id"] for row in rows if row.get("sample_id")}
    splits_dir = fastdime_dir / "splits"
    split_candidates = list(splits_dir.glob("*")) if splits_dir.is_dir() else []
    overlaps: list[str] = []

    for split_file in split_candidates:
        if not split_file.is_file() or "train" not in split_file.name.lower():
            continue
        text = split_file.read_text(encoding="utf-8", errors="ignore")
        tokens = {
            tok.strip() for line in text.splitlines() for tok in line.split(",") if tok.strip()
        }
        shared = sorted(audit_ids & tokens)
        if shared:
            overlaps.extend(shared[:10])

    return len(overlaps) == 0, overlaps


def write_fastdime_config_override(
    fastdime_dir: Path,
    datasets_root: Path,
    pretrained_dir: Path,
) -> Path:
    """Write local `config_cf_override.py` for non-interactive Colab/Python 3.9 execution."""
    override_path = fastdime_dir / "config_cf_override.py"
    override_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        f'DATASET_ROOT = "{datasets_root.as_posix()}"\n'
        f'PRETRAINED_DIR = "{pretrained_dir.as_posix()}"\n'
        'OUTPUT_DIR = "records/cf_generating"\n'
        "TAU = 160\n"
        "TAU_W = 80\n"
        'MODEL_VAR = "FastDiME-2+"\n'
        "RESCALE_T = False\n"
    )
    override_path.write_text(content, encoding="utf-8")
    return override_path


def _ensure_drive_weights(pretrained_dir: Path, download_weights: bool) -> tuple[bool, str]:
    """Verify Drive weights under `pretrained_dir`, optionally fetching via `gdown`."""
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    existing = [
        p
        for p in pretrained_dir.rglob("*")
        if p.is_file() and p.suffix in {".pt", ".pth", ".zip"}
    ]
    if existing:
        return True, f"Found {len(existing)} cached pretrained weight file(s)."
    if not download_weights:
        return False, "Pretrained FastDiME_Med weights not cached locally."

    try:
        import gdown

        archive_path = pretrained_dir / "fastdime_med_weights.zip"
        url = f"https://drive.google.com/uc?id={FASTDIME_GDRIVE_FILE_ID}"
        gdown.download(url, str(archive_path), quiet=False)
        if not archive_path.is_file() or archive_path.stat().st_size == 0:
            return False, "gdown download produced empty file."
        if archive_path.suffix == ".zip":
            shutil.unpack_archive(str(archive_path), str(pretrained_dir))
        return True, "Downloaded and unpacked FastDiME_Med weights."
    except Exception as exc:  # noqa: BLE001
        return False, f"Drive download failed: {exc}"


def _update_spike_report(artifacts_dir: Path, check_payload: dict[str, Any], cf_mode: str) -> None:
    report_path = artifacts_dir / "day1_spike_report.json"
    if report_path.is_file():
        data = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        data = {}
    data["track_b_fastdime_check"] = check_payload
    data["track_b_cf_mode"] = cf_mode
    report_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_fastdime_day1_check(
    artifacts_dir: Path = Path("artifacts"),
    fastdime_dir: Path = Path("external/FastDiME_Med"),
    pretrained_dir: Path = Path("pretrained_models"),
    datasets_root: Path = Path("datasets/isic"),
    clone_repo: bool = False,
    download_weights: bool = False,
) -> dict[str, Any]:
    """Validate FastDiME_Med availability, Drive archive, split non-overlap, and staging."""
    rows = read_isic_cf_input(artifacts_dir / "isic_cf_input.csv")
    staging_counts = stage_fastdime_dataset(rows, datasets_root=datasets_root) if rows else {}

    if clone_repo and not fastdime_dir.exists():
        fastdime_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", FASTDIME_REPO_URL, str(fastdime_dir)],
            check=False,
        )

    repo_present = fastdime_dir.is_dir()
    guided_diff_present = importlib.util.find_spec("guided_diffusion") is not None
    disjoint_ok, overlaps = check_fastdime_split_disjointness(rows, fastdime_dir=fastdime_dir)
    weights_ok, weights_msg = _ensure_drive_weights(
        pretrained_dir=pretrained_dir,
        download_weights=download_weights,
    )

    override_path: str | None = None
    if repo_present:
        override_path = str(
            write_fastdime_config_override(
                fastdime_dir=fastdime_dir,
                datasets_root=datasets_root,
                pretrained_dir=pretrained_dir,
            )
        )

    all_ready = repo_present and guided_diff_present and weights_ok and disjoint_ok
    cf_mode = "fastdime_med" if all_ready else "inpaint_fallback"

    payload: dict[str, Any] = {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "cf_input_rows": len(rows),
        "staging_counts": staging_counts,
        "repo_present": repo_present,
        "guided_diffusion_installed": guided_diff_present,
        "weights_ready": weights_ok,
        "weights_message": weights_msg,
        "split_disjoint": disjoint_ok,
        "overlap_sample_ids": overlaps,
        "config_override_path": override_path,
        "selected_cf_mode": cf_mode,
    }
    _update_spike_report(artifacts_dir=artifacts_dir, check_payload=payload, cf_mode=cf_mode)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Day-1/Day-2 FastDiME_Med check & fallback gate.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--fastdime-dir", type=Path, default=Path("external/FastDiME_Med"))
    parser.add_argument("--pretrained-dir", type=Path, default=Path("pretrained_models"))
    parser.add_argument("--datasets-root", type=Path, default=Path("datasets/isic"))
    parser.add_argument("--clone", action="store_true")
    parser.add_argument("--download-weights", action="store_true")
    args = parser.parse_args()
    run_fastdime_day1_check(
        artifacts_dir=args.artifacts_dir,
        fastdime_dir=args.fastdime_dir,
        pretrained_dir=args.pretrained_dir,
        datasets_root=args.datasets_root,
        clone_repo=args.clone,
        download_weights=args.download_weights,
    )


if __name__ == "__main__":
    main()
