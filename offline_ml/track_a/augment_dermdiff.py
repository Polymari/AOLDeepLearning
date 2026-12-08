"""Track A conditional generative augmentation (diffusers SD v1-4) and fidelity gates."""

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from src.common.config import DEFAULT_CONFIG_PATH, load_pipeline_config
from src.contracts.schemas import SplitManifest

FST_ROMAN = {"I-II": "I-II", "III-IV": "III-IV", "V-VI": "V-VI"}


def _export_imagefolder(train_df: pd.DataFrame, out_dir: Path) -> Path:
    """Export real `CleanPatrick` train images as HF ImageFolder + metadata.jsonl."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "metadata.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for _, row in train_df.iterrows():
            src = Path(str(row["image_relpath"]))
            if not src.is_file():
                continue
            dst_name = f"{row['sample_id']}.png"
            dst_path = out_dir / dst_name
            if not dst_path.is_file():
                with Image.open(src) as img:
                    img.convert("RGB").resize((512, 512)).save(dst_path, format="PNG")
            fst = str(row["fst_stratum"])
            dx = str(row["diagnostic_raw"]).strip()
            prompt = f"a clinical skin lesion photo of {dx} on Fitzpatrick skin type {fst}"
            handle.write(json.dumps({"file_name": dst_name, "text": prompt}) + "\n")
    return jsonl_path


def _resolve_diffusers_train_script(cache_dir: Path) -> Path:
    """Locate bundled diffusers `train_text_to_image.py` or fetch matching v0.27.2 script."""
    import diffusers

    pkg_dir = Path(diffusers.__file__).resolve().parent
    local_candidates = [
        pkg_dir.parent.parent / "examples" / "text_to_image" / "train_text_to_image.py",
        cache_dir / "train_text_to_image.py",
    ]
    for cand in local_candidates:
        if cand.is_file():
            return cand

    import urllib.request

    url = (
        "https://raw.githubusercontent.com/huggingface/diffusers/"
        "v0.27.2/examples/text_to_image/train_text_to_image.py"
    )
    dst = cache_dir / "train_text_to_image.py"
    dst.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dst)
    return dst


def _compute_kid_and_fid(
    real_paths: list[Path],
    syn_paths: list[Path],
    device: str,
) -> tuple[float, float]:
    """Compute Kernel Inception Distance and Frechet Inception Distance vs full train split."""
    import torch
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance
    from torchvision import transforms

    resize_299 = transforms.Compose(
        [
            transforms.Resize((299, 299)),
            transforms.PILToTensor(),
        ]
    )
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    subset_size = max(2, min(100, len(syn_paths), len(real_paths)))
    kid = KernelInceptionDistance(feature=2048, subset_size=subset_size, normalize=False).to(device)

    def _feed_paths(paths: list[Path], is_real: bool) -> None:
        batch: list[torch.Tensor] = []
        for p in paths:
            with Image.open(p) as img:
                batch.append(resize_299(img.convert("RGB")))
            if len(batch) == 32 or p == paths[-1]:
                tensor = torch.stack(batch, dim=0).to(device)
                fid.update(tensor, real=is_real)
                kid.update(tensor, real=is_real)
                batch.clear()

    _feed_paths(real_paths, is_real=True)
    _feed_paths(syn_paths, is_real=False)
    kid_mean, _ = kid.compute()
    fid_val = fid.compute()
    return float(kid_mean.item()), float(fid_val.item())


def run_dermdiff_or_reweight(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    artifacts_dir: str | Path = "artifacts",
) -> dict[str, Any]:
    """Execute conditional DermDiff augmentation or trigger clean `reweight_only` fallback."""
    cfg = load_pipeline_config(config_path)
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits_text = (out_dir / "splits.json").read_text(encoding="utf-8")
    splits = SplitManifest.model_validate_json(splits_text)
    records_df = pd.read_parquet(out_dir / "splits_records.parquet")
    manifest_path = out_dir / "dermdiff_manifest.parquet"
    report_path = out_dir / "dermdiff_report.json"

    empty_manifest = pd.DataFrame(
        columns=["sample_id", "y_true", "fst_stratum", "diagnostic_raw", "image_relpath"]
    )

    if not splits.track_a_enabled:
        print("[DermDiff] Track A disabled -> reweight_only.", flush=True)
        report = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "effective_augment_mode": "reweight_only",
            "reason": "Track A is disabled in splits.json.",
            "synthetic_count": 0,
        }
        empty_manifest.to_parquet(manifest_path, index=False)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    spike_path = out_dir / "day1_spike_report.json"
    spike = json.loads(spike_path.read_text(encoding="utf-8")) if spike_path.is_file() else {}
    day1_feasible = bool(spike.get("dermdiff", {}).get("dermdiff_feasible", False))

    if cfg.get("augment_mode") != "dermdiff" or not day1_feasible:
        print(
            "[DermDiff] Day-1 gate reported infeasible -> using balanced reweight_only fallback.",
            flush=True,
        )
        report = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "effective_augment_mode": "reweight_only",
            "reason": "augment_mode != dermdiff or Day-1 GPU/HF gate reported infeasible.",
            "synthetic_count": 0,
        }
        empty_manifest.to_parquet(manifest_path, index=False)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    import torch
    from diffusers import DiffusionPipeline

    start_ts = time.perf_counter()
    cp_train = records_df.loc[
        (records_df["dataset_id"] == "cleanpatrick") & (records_df["split"] == "train")
    ].copy()
    print(f"[DermDiff] Exporting {len(cp_train)} CleanPatrick train images at 512px...", flush=True)
    dataset_dir = out_dir / "cache" / "dermdiff_dataset"
    _export_imagefolder(cp_train, dataset_dir)

    script_path = _resolve_diffusers_train_script(out_dir / "cache")
    sd_model_dir = out_dir / "cache" / "dermdiff_sd_unet"
    max_steps = int(cfg["dermdiff_max_train_steps"])
    max_hours = float(cfg["dermdiff_max_gpu_hours"])

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    mixed_prec = "bf16" if use_bf16 else "fp16"
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(
        f"[DermDiff] Launching accelerate SD v1-4 fine-tuning ({mixed_prec}, steps={max_steps})...",
        flush=True,
    )

    cmd = [
        "accelerate",
        "launch",
        f"--mixed_precision={mixed_prec}",
        str(script_path),
        "--pretrained_model_name_or_path=CompVis/stable-diffusion-v1-4",
        f"--train_data_dir={dataset_dir}",
        "--resolution=512",
        "--center_crop",
        "--random_flip",
        "--train_batch_size=1",
        "--gradient_accumulation_steps=4",
        "--gradient_checkpointing",
        f"--max_train_steps={max_steps}",
        "--learning_rate=1e-5",
        "--lr_scheduler=constant",
        f"--output_dir={sd_model_dir}",
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(f"  [SD-Train] {line.rstrip()}", flush=True)
    ret = proc.wait(timeout=int(max_hours * 3600))
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)

    elapsed_hours = (time.perf_counter() - start_ts) / 3600.0
    if elapsed_hours > max_hours:
        report = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "effective_augment_mode": "reweight_only",
            "reason": f"DermDiff runtime {elapsed_hours:.2f}h exceeded {max_hours:.2f}h budget.",
            "synthetic_count": 0,
        }
        empty_manifest.to_parquet(manifest_path, index=False)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = DiffusionPipeline.from_pretrained(
        str(sd_model_dir),
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)

    gen_dir = out_dir / "cache" / "dermdiff_gen"
    gen_dir.mkdir(parents=True, exist_ok=True)
    max_samples = int(cfg["dermdiff_max_synthetic_samples"])
    img_size = int(cfg["image_size"])
    generator = torch.Generator(device=device).manual_seed(int(cfg["seed"]))

    syn_rows: list[dict[str, Any]] = []
    syn_paths: list[Path] = []
    prompts = [
        (1, "melanoma", "a clinical skin lesion photo of melanoma on Fitzpatrick skin type V-VI"),
        (0, "nevus", "a clinical skin lesion photo of nevus on Fitzpatrick skin type V-VI"),
    ]
    print(f"[DermDiff] Sampling {max_samples} synthetic FST V-VI images ({dtype})...", flush=True)
    for idx in range(max_samples):
        y_val, dx_raw, prompt = prompts[idx % 2]
        out_img = pipe(
            prompt,
            num_inference_steps=30,
            guidance_scale=7.5,
            generator=generator,
        ).images[0]
        resized = out_img.convert("RGB").resize((img_size, img_size))
        sample_id = f"dermdiff_{idx:05d}"
        out_path = gen_dir / f"{sample_id}.png"
        resized.save(out_path, format="PNG")
        syn_paths.append(out_path)
        syn_rows.append(
            {
                "sample_id": sample_id,
                "y_true": y_val,
                "fst_stratum": "V-VI",
                "diagnostic_raw": dx_raw,
                "image_relpath": str(out_path),
            }
        )
        if (idx + 1) % 100 == 0 or (idx + 1) == max_samples:
            elapsed_m = (time.perf_counter() - start_ts) / 60.0
            print(f"  [DermDiff] Sampled {idx + 1}/{max_samples} ({elapsed_m:.1f}m)", flush=True)

    real_paths = [Path(p) for p in cp_train["image_relpath"].tolist() if Path(p).is_file()]
    print(f"[DermDiff] Evaluating KID & FID vs {len(real_paths)} real train images...", flush=True)
    kid_score, fid_score = _compute_kid_and_fid(real_paths, syn_paths, device=device)

    kid_gate = float(cfg["dermdiff_max_kid"])
    fid_gate = float(cfg["dermdiff_max_fid"])
    passed_quality = (kid_score <= kid_gate) and (fid_score <= fid_gate)
    effective_mode = "dermdiff" if passed_quality else "reweight_only"
    print(
        f"[DermDiff] KID={kid_score:.4f} (gate<={kid_gate}), "
        f"FID={fid_score:.2f} (gate<={fid_gate}) -> {effective_mode}",
        flush=True,
    )

    syn_df = pd.DataFrame(syn_rows) if syn_rows else empty_manifest
    syn_df.to_parquet(manifest_path, index=False)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "effective_augment_mode": effective_mode,
        "runtime_hours": round(elapsed_hours, 4),
        "synthetic_count": int(len(syn_df)),
        "kid": round(kid_score, 6),
        "fid": round(fid_score, 4),
        "reason": "Passed KID/FID gates." if passed_quality else "Failed KID/FID gate.",
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track A DermDiff synthesis or fallback.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    run_dermdiff_or_reweight(config_path=args.config, artifacts_dir=args.artifacts_dir)


if __name__ == "__main__":
    main()
