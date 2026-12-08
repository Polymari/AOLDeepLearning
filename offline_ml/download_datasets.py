"""Automated public dataset acquisition for CleanPatrick/Fitzpatrick17k, PAD-UFES-20, and ISIC 2018.

Populates the raw directory layout expected by `src/common/datasets.py` and
`offline_ml/track_a/day1_spike.py`. Can be run locally or on Google Colab Pro.
"""

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import DEFAULT_CONFIG_PATH, load_pipeline_config

FITZPATRICK_CSV_URL = (
    "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"
)
ISIC_INPUT_URL = (
    "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_Training_Input.zip"
)
ISIC_GT_URL = (
    "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_Training_GroundTruth.zip"
)
ISIC_GROUPINGS_URL = (
    "https://isic-archive.s3.amazonaws.com/challenges/2018/"
    "ISIC2018_Task3_Training_LesionGroupings.csv"
)


def _download_file(url: str, dst_path: Path, chunk_size: int = 1024 * 1024) -> None:
    """Download a file via HTTPS streaming cleanly into `dst_path`."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as handle:
        total = resp.headers.get("Content-Length")
        total_mb = int(total) / (1024**2) if total and total.isdigit() else None
        downloaded = 0
        last_log_mb = -50.0
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)
            dl_mb = downloaded / (1024**2)
            if total_mb and dl_mb - last_log_mb >= 100.0:
                print(f"  {dst_path.name}: {dl_mb:.0f} / {total_mb:.0f} MB", flush=True)
                last_log_mb = dl_mb
    shutil.move(str(tmp_path), str(dst_path))


def download_fitzpatrick17k(raw_dir: Path) -> dict[str, Any]:
    """Download `fitzpatrick17k.csv` and materialize `images/{md5hash}.jpg` via HF mirror."""
    from datasets import load_dataset

    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / "fitzpatrick17k.csv"
    if not csv_path.is_file():
        print(f"[Fitzpatrick17k] Downloading metadata CSV -> {csv_path}", flush=True)
        _download_file(FITZPATRICK_CSV_URL, csv_path)

    images_dir = raw_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    print("[Fitzpatrick17k] Loading Hugging Face mirror Layered-Labs/Fitzpatrick17k...", flush=True)
    ds = load_dataset("Layered-Labs/Fitzpatrick17k", split="train")
    written = 0
    skipped = 0
    for row in ds:
        md5 = str(row["md5hash"])
        out_img = images_dir / f"{md5}.jpg"
        if out_img.is_file():
            skipped += 1
            continue
        pil_img = row.get("image")
        if pil_img is None:
            continue
        pil_img.convert("RGB").save(out_img, format="JPEG", quality=95)
        written += 1
        if written % 2500 == 0:
            print(f"  [Fitzpatrick17k] Exported {written} images...", flush=True)

    print(f"[Fitzpatrick17k] Done: {written} written, {skipped} already present.", flush=True)
    return {"written": written, "skipped": skipped}


def download_pad_ufes_20(raw_dir: Path) -> dict[str, Any]:
    """Download `chehablab/PAD-UFES-20` into `metadata.csv` and `imgs_part_1/`."""
    from datasets import load_dataset

    raw_dir.mkdir(parents=True, exist_ok=True)
    img_dir = raw_dir / "imgs_part_1"
    img_dir.mkdir(parents=True, exist_ok=True)
    meta_path = raw_dir / "metadata.csv"

    print("[PAD-UFES-20] Loading Hugging Face mirror chehablab/PAD-UFES-20...", flush=True)
    ds = load_dataset("chehablab/PAD-UFES-20", split="train")

    records: list[dict[str, Any]] = []
    written = 0
    skipped = 0
    total_pad = len(ds)
    for row in ds:
        img_id = str(row["image_id"])
        img_name = img_id if img_id.lower().endswith((".png", ".jpg", ".jpeg")) else f"{img_id}.png"
        out_img = img_dir / img_name
        if not out_img.is_file():
            pil_img = row.get("image")
            if pil_img is not None:
                pil_img.convert("RGB").save(out_img, format="PNG", compress_level=1)
                written += 1
        else:
            skipped += 1

        processed = written + skipped
        if processed % 250 == 0 or processed == total_pad:
            print(
                f"  [PAD-UFES-20] Progress: {processed}/{total_pad} "
                f"(written={written}, cached={skipped})",
                flush=True,
            )

        meta_row = {k: v for k, v in row.items() if k != "image"}
        meta_row["img_id"] = img_name
        if meta_row.get("fitspatrick") == "":
            meta_row["fitspatrick"] = None
        records.append(meta_row)

    pd.DataFrame(records).to_csv(meta_path, index=False)
    print(
        f"[PAD-UFES-20] Done: {len(records)} metadata rows, {written} written, {skipped} cached.",
        flush=True,
    )
    return {"rows": len(records), "written": written, "skipped": skipped}


def download_isic_2018(raw_dir: Path) -> dict[str, Any]:
    """Download and extract ISIC 2018 Task 3 inputs, ground truth CSV, and lesion groupings."""
    raw_dir.mkdir(parents=True, exist_ok=True)

    grp_path = raw_dir / "ISIC2018_Task3_Training_LesionGroupings.csv"
    if not grp_path.is_file():
        print("[ISIC 2018] Downloading lesion groupings CSV...", flush=True)
        _download_file(ISIC_GROUPINGS_URL, grp_path)

    gt_csv = raw_dir / "ISIC2018_Task3_Training_GroundTruth.csv"
    if not gt_csv.is_file():
        gt_zip = raw_dir / "ISIC2018_Task3_Training_GroundTruth.zip"
        print("[ISIC 2018] Downloading ground truth archive...", flush=True)
        _download_file(ISIC_GT_URL, gt_zip)
        with zipfile.ZipFile(gt_zip, "r") as zf:
            for member in zf.namelist():
                if member.endswith("ISIC2018_Task3_Training_GroundTruth.csv"):
                    with zf.open(member) as src, gt_csv.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        gt_zip.unlink(missing_ok=True)

    input_dir = raw_dir / "ISIC2018_Task3_Training_Input"
    existing_imgs = list(input_dir.glob("*.jpg")) if input_dir.is_dir() else []
    if len(existing_imgs) < 10000:
        in_zip = raw_dir / "ISIC2018_Task3_Training_Input.zip"
        print("[ISIC 2018] Downloading Task 3 training images (~2.64 GB)...", flush=True)
        _download_file(ISIC_INPUT_URL, in_zip)
        print("[ISIC 2018] Extracting Task 3 images...", flush=True)
        input_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(in_zip, "r") as zf:
            for member in zf.namelist():
                if member.lower().endswith(".jpg"):
                    target = input_dir / Path(member).name
                    if not target.is_file():
                        with zf.open(member) as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
        in_zip.unlink(missing_ok=True)
        existing_imgs = list(input_dir.glob("*.jpg"))

    print(f"[ISIC 2018] Done: {len(existing_imgs)} images verified.", flush=True)
    return {"images": len(existing_imgs)}


def prefetch_cleanpatrick_table() -> int:
    """Download and cache `Digital-Dermatology/CleanPatrick` HF table."""
    from datasets import load_dataset

    print("[CleanPatrick] Caching Digital-Dermatology/CleanPatrick...", flush=True)
    ds = load_dataset("Digital-Dermatology/CleanPatrick", "Combined Annotations", split="test")
    print(f"[CleanPatrick] Cached {len(ds)} rows.", flush=True)
    return len(ds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public datasets for Derm Auditor.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["all"],
        choices=["all", "cleanpatrick", "fitzpatrick", "pad", "isic"],
    )
    args = parser.parse_args()
    cfg = load_pipeline_config(args.config)
    targets = set(args.targets)
    run_all = "all" in targets

    if run_all or "cleanpatrick" in targets:
        prefetch_cleanpatrick_table()
    if run_all or "fitzpatrick" in targets:
        download_fitzpatrick17k(Path(cfg["raw_fitzpatrick_dir"]))
    if run_all or "pad" in targets:
        download_pad_ufes_20(Path(cfg["raw_pad_dir"]))
    if run_all or "isic" in targets:
        download_isic_2018(Path(cfg["raw_isic_dir"]))


if __name__ == "__main__":
    main()
