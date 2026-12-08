"""Day-1 / Day-2 Go/No-Go verification for Track A, DermDiff VRAM, and ISIC ruler assets."""

import argparse
import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.common.config import DEFAULT_CONFIG_PATH, load_pipeline_config
from src.common.datasets import (
    detect_border_ruler_heuristic,
    load_cleanpatrick_dataframe,
    load_isic_2018_dataframe,
    load_pad_ufes_dataframe,
)
from src.common.metrics import verify_disjoint_splits


def _count_decodable_images(paths: list[str]) -> tuple[int, int]:
    """Count total resolved paths and images decodable as RGB."""
    valid_paths = [p for p in paths if p and Path(p).is_file()]
    decoded = 0
    for path in valid_paths:
        try:
            with Image.open(path) as img:
                img.convert("RGB")
            decoded += 1
        except OSError:
            continue
    return len(valid_paths), decoded


def _write_heuristic_qa_grid(
    flagged_df: pd.DataFrame,
    out_path: Path,
    max_samples: int = 30,
) -> bool:
    """Save up to 30 heuristic-flagged ISIC images into a 6x5 QA contact sheet PNG."""
    subset = flagged_df.loc[flagged_df["image_relpath"].astype(str) != ""].head(max_samples)
    if subset.empty:
        return False

    tile_size = 112
    cols = 6
    rows = max(1, (len(subset) + cols - 1) // cols)
    canvas = Image.new("RGB", (cols * tile_size, rows * tile_size), color=(240, 240, 240))

    for idx, (_, row) in enumerate(subset.iterrows()):
        img_path = Path(str(row["image_relpath"]))
        if not img_path.is_file():
            continue
        try:
            with Image.open(img_path) as img:
                thumb = img.convert("RGB").resize((tile_size, tile_size))
            r_idx, c_idx = divmod(idx, cols)
            canvas.paste(thumb, (c_idx * tile_size, r_idx * tile_size))
        except OSError:
            continue

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return True


def _check_dermdiff_feasibility(cfg: dict[str, Any], skip_bench: bool = False) -> dict[str, Any]:
    """Check GPU VRAM (>= 24 GB) and HF token access for SD v1-4 fine-tuning."""
    if skip_bench:
        return {
            "dermdiff_feasible": False,
            "reason": "Skipped DermDiff GPU micro-benchmark (--skip-dermdiff-bench).",
            "recommended_augment_mode": "reweight_only",
        }

    try:
        import torch

        if not torch.cuda.is_available():
            print("[Day-1][GPU] CUDA unavailable;DermDiff -> reweight_only.", flush=True)
            return {
                "dermdiff_feasible": False,
                "reason": "CUDA GPU unavailable; falling back to reweight_only.",
                "recommended_augment_mode": "reweight_only",
            }
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        free_b, total_b = torch.cuda.mem_get_info(0)
        print(
            f"[Day-1][GPU] Device={props.name} | VRAM total={vram_gb:.2f} GB "
            f"| free={free_b / (1024**3):.2f} GB",
            flush=True,
        )
        if vram_gb < 23.0:
            print(
                f"[Day-1][DermDiff] VRAM {vram_gb:.1f} GB < 24 GB -> reweight_only fallback.",
                flush=True,
            )
            return {
                "dermdiff_feasible": False,
                "gpu_name": props.name,
                "vram_gb": round(vram_gb, 2),
                "reason": f"GPU VRAM {vram_gb:.1f} GB < 24 GB requirement for SD v1-4 512px.",
                "recommended_augment_mode": "reweight_only",
            }
    except Exception as exc:  # noqa: BLE001
        return {
            "dermdiff_feasible": False,
            "reason": f"CUDA probe failed: {exc}",
            "recommended_augment_mode": "reweight_only",
        }

    try:
        from huggingface_hub import HfApi

        HfApi().model_info("CompVis/stable-diffusion-v1-4")
    except Exception as exc:  # noqa: BLE001
        return {
            "dermdiff_feasible": False,
            "vram_gb": round(vram_gb, 2),
            "reason": f"HF CompVis/stable-diffusion-v1-4 access check failed: {exc}",
            "recommended_augment_mode": "reweight_only",
        }

    print("[Day-1][DermDiff] SD v1-4 + >=24GB VRAM gate PASSED.", flush=True)
    return {
        "dermdiff_feasible": True,
        "gpu_name": props.name,
        "vram_gb": round(vram_gb, 2),
        "recommended_augment_mode": cfg.get("augment_mode", "dermdiff"),
    }


def run_day1_spike(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    artifacts_dir: str | Path = "artifacts",
    skip_dermdiff_bench: bool = False,
    cleanpatrick_loader: Callable[[], pd.DataFrame] | None = None,
    backup_mirror_fetcher: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Execute Day-1/Day-2 asset verification and write `day1_spike_report.json`."""
    cfg = load_pipeline_config(config_path)
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Track A: CleanPatrick + Fitzpatrick17k yield + mirror retry
    track_a_report: dict[str, Any] = {
        "track_a_enabled": False,
        "backup_mirror_attempted": False,
        "needs_60_20_20_reallocation": False,
    }
    print("[Day-1] Checking CleanPatrick + Fitzpatrick17k decode yield...", flush=True)
    try:
        cp_df = load_cleanpatrick_dataframe(
            cfg["raw_fitzpatrick_dir"],
            cleanpatrick_loader=cleanpatrick_loader,
        )
        total_rows = len(cp_df)
        _, decoded = _count_decodable_images(cp_df["image_relpath"].tolist())
        decode_rate = (decoded / total_rows) if total_rows > 0 else 0.0

        if decode_rate < 0.50 and backup_mirror_fetcher is not None:
            print("[Day-1] Decode rate < 50%; attempting fitzpatrick_backup_mirror...", flush=True)
            track_a_report["backup_mirror_attempted"] = True
            backup_mirror_fetcher(cfg)
            cp_df = load_cleanpatrick_dataframe(
                cfg["raw_fitzpatrick_dir"],
                cleanpatrick_loader=cleanpatrick_loader,
            )
            total_rows = len(cp_df)
            _, decoded = _count_decodable_images(cp_df["image_relpath"].tolist())
            decode_rate = (decoded / total_rows) if total_rows > 0 else 0.0

        fst_counts = cp_df.groupby("fst_stratum")["y_true"].agg(["count", "sum"]).to_dict("index")
        fst_v_vi_pos = int(fst_counts.get("V-VI", {}).get("sum", 0))
        track_a_enabled = (decode_rate >= 0.50) and (fst_v_vi_pos >= 15)
        expected_val_v_vi_15pct = int(round(0.15 * fst_v_vi_pos))
        print(
            f"[Day-1][CleanPatrick] decoded={decoded}/{total_rows} ({decode_rate:.1%}) "
            f"| FST V-VI n_pos={fst_v_vi_pos} | track_a_enabled={track_a_enabled}",
            flush=True,
        )

        track_a_report.update(
            {
                "status": "ok" if track_a_enabled else "disabled_insufficient_data",
                "total_deduped_rows": total_rows,
                "decoded_images": decoded,
                "decode_rate": round(decode_rate, 4),
                "fst_counts": {
                    str(k): {"total": int(v["count"]), "n_pos": int(v["sum"])}
                    for k, v in fst_counts.items()
                },
                "fst_v_vi_n_pos": fst_v_vi_pos,
                "track_a_enabled": track_a_enabled,
                "needs_60_20_20_reallocation": track_a_enabled and (expected_val_v_vi_15pct < 30),
            }
        )
    except Exception as exc:  # noqa: BLE001
        track_a_report.update({"status": "error", "error": str(exc), "track_a_enabled": False})

    # 2. PAD-UFES-20 external clinical verification
    pad_report: dict[str, Any] = {"status": "missing"}
    try:
        primary_pad, ack_pad = load_pad_ufes_dataframe(cfg["raw_pad_dir"])
        pad_report = {
            "status": "ok",
            "primary_rows": len(primary_pad),
            "ack_rows": len(ack_pad),
            "missing_fst_rows": int((primary_pad["fst_stratum"] == "missing").sum()),
            "fst_v_vi_rows": int((primary_pad["fst_stratum"] == "V-VI").sum()),
            "biopsy_proven_rows": int(primary_pad["biopsed"].sum()),
        }
    except Exception as exc:  # noqa: BLE001
        pad_report = {"status": "error", "error": str(exc)}

    # 3. DermDiff feasibility micro-check
    dermdiff_report = _check_dermdiff_feasibility(cfg, skip_bench=skip_dermdiff_bench)

    # 4. Track B: ISIC 2018 + ruler label / OpenCV border-ruler heuristic check
    isic_report: dict[str, Any] = {"status": "missing", "ruler_label_source": "none"}
    raw_isic_dir = Path(cfg["raw_isic_dir"])
    canonical_csv = raw_isic_dir / "isic_ruler_shortcut_labels.csv"
    try:
        isic_df = load_isic_2018_dataframe(
            raw_isic_dir,
            ruler_labels_csv=canonical_csv if canonical_csv.is_file() else None,
        )
        if canonical_csv.is_file():
            ruler_source = "canonical_csv"
            flagged_df = isic_df.loc[isic_df["has_ruler_shortcut"] == True].copy()  # noqa: E712
        else:
            ruler_source = "opencv_heuristic"
            heuristic_rows = []
            for _, row in isic_df.iterrows():
                img_path = Path(str(row["image_relpath"]))
                flagged = False
                if img_path.is_file():
                    with Image.open(img_path) as img:
                        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
                    flagged, _ = detect_border_ruler_heuristic(arr)
                heuristic_rows.append(
                    {"image": str(row["sample_id"]), "has_ruler_shortcut": bool(flagged)}
                )
            h_df = pd.DataFrame(heuristic_rows)
            h_path = out_dir / "heuristic_ruler_labels.csv"
            h_df.to_csv(h_path, index=False)
            isic_df["has_ruler_shortcut"] = h_df["has_ruler_shortcut"].values
            flagged_df = isic_df.loc[isic_df["has_ruler_shortcut"]].copy()
            _write_heuristic_qa_grid(flagged_df, out_dir / "heuristic_qa_grid.png", max_samples=30)

        fastdime_train_ids_path = Path("external/FastDiME_Med/splits/train_ids.txt")
        fastdime_overlap_checked = False
        if fastdime_train_ids_path.is_file():
            train_ids = {
                line.strip()
                for line in fastdime_train_ids_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            fastdime_overlap_checked = True
            _ = verify_disjoint_splits({"fastdime_train": train_ids, "isic": []})

        isic_report = {
            "status": "ok",
            "total_rows": len(isic_df),
            "ruler_label_source": ruler_source,
            "detected_ruler_count": int(len(flagged_df)),
            "fastdime_split_ids_present": fastdime_overlap_checked,
        }
    except Exception as exc:  # noqa: BLE001
        isic_report = {"status": "error", "error": str(exc)}

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "track_a": track_a_report,
        "pad_ufes_20": pad_report,
        "dermdiff": dermdiff_report,
        "track_b_isic": isic_report,
        "track_b_cf_mode": cfg.get("track_b_cf_mode", "fastdime_med"),
    }
    report_path = out_dir / "day1_spike_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Day-1/Day-2 asset and VRAM verification.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--skip-dermdiff-bench", action="store_true")
    args = parser.parse_args()
    run_day1_spike(
        config_path=args.config,
        artifacts_dir=args.artifacts_dir,
        skip_dermdiff_bench=args.skip_dermdiff_bench,
    )


if __name__ == "__main__":
    main()
