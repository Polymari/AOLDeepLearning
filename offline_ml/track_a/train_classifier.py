"""Track A ConvNeXt-Tiny training for baseline and augmented/reweighted variants."""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import save_file
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

from src.common.config import DEFAULT_CONFIG_PATH, load_pipeline_config
from src.common.transforms import get_eval_transform, get_train_transform
from src.contracts.schemas import Modality, SplitManifest


class _ImageTableDataset(Dataset):
    """Dataset reading image paths, binary labels, and optional sample weights."""

    def __init__(self, df: pd.DataFrame, transform: Any) -> None:
        self.paths = [str(p) for p in df["image_relpath"].tolist()]
        self.labels = [int(y) for y in df["y_true"].tolist()]
        if "sample_weight" in df.columns:
            self.weights = [float(w) for w in df["sample_weight"].tolist()]
        else:
            self.weights = [1.0] * len(self.paths)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, float]:
        with Image.open(self.paths[idx]) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, self.labels[idx], self.weights[idx]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compute_reweight_weights(df: pd.DataFrame, cap: float = 5.0) -> pd.Series:
    """Compute mean-normalized inverse-frequency sample weights per `(y_true, fst_stratum)`."""
    keys = df["y_true"].astype(str) + "_" + df["fst_stratum"].astype(str)
    counts = keys.value_counts()
    mean_count = float(counts.mean()) if len(counts) > 0 else 1.0
    raw = keys.map(lambda k: (mean_count / float(counts[k])) ** 0.75)
    clipped = raw.clip(lower=0.5, upper=cap).astype(float)
    mean_w = float(clipped.mean())
    return (clipped / mean_w) if mean_w > 0 else clipped


def _format_gpu_stats(device: torch.device) -> str:
    """Return compact GPU device, memory allocated, and peak VRAM stats string."""
    if device.type != "cuda":
        return "device=cpu"
    alloc_mb = torch.cuda.memory_allocated(device) / (1024**2)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    free_b, total_b = torch.cuda.mem_get_info(device)
    used_gb = (total_b - free_b) / (1024**3)
    total_gb = total_b / (1024**3)
    return (
        f"gpu={torch.cuda.get_device_name(device)} | "
        f"vram_alloc={alloc_mb:.0f}MB (peak={peak_mb:.0f}MB, free={total_gb - used_gb:.1f}/"
        f"{total_gb:.1f}GB)"
    )


def _train_single_model(
    model_label: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    backbone: str,
    num_classes: int,
    image_size: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    pretrained: bool,
    save_path: Path,
) -> dict[str, Any]:
    """Train a 2-class ConvNeXt model and save best val_auroc checkpoint as .safetensors."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    workers = 2 if (use_cuda and len(train_df) >= 64) else 0

    print(
        f"[{model_label}] Starting training: n_train={len(train_df)}, n_val={len(val_df)}, "
        f"epochs={epochs}, batch_size={batch_size}, workers={workers}, "
        f"{_format_gpu_stats(device)}",
        flush=True,
    )

    train_loader = DataLoader(
        _ImageTableDataset(train_df, get_train_transform(image_size, Modality.CLINICAL_PHOTO)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        _ImageTableDataset(val_df, get_eval_transform(image_size, crop_mode="center_crop")),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=use_cuda,
    )

    model = timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    best_score = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    total_epochs = max(1, epochs)

    for epoch_idx in range(1, total_epochs + 1):
        ep_start = time.perf_counter()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        running_loss = 0.0
        n_batches = 0

        for imgs, labels, weights in train_loader:
            imgs = imgs.to(device, non_blocking=use_cuda)
            labels_t = torch.as_tensor(labels, dtype=torch.long, device=device)
            weights_t = torch.as_tensor(weights, dtype=torch.float32, device=device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                logits = model(imgs)
                losses = criterion(logits, labels_t)
                loss = torch.mean(losses * weights_t)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            n_batches += 1

        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        model.eval()
        val_probs: list[float] = []
        val_targets: list[int] = []
        val_losses: list[float] = []
        with torch.no_grad():
            for imgs, labels, _ in val_loader:
                imgs = imgs.to(device, non_blocking=use_cuda)
                labels_t = torch.as_tensor(labels, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    logits = model(imgs)
                    batch_loss = nn.functional.cross_entropy(logits, labels_t).item()
                val_losses.append(batch_loss)
                probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
                val_probs.extend(probs)
                val_targets.extend([int(y) for y in labels])

        if len(set(val_targets)) >= 2:
            score = float(roc_auc_score(val_targets, val_probs))
        else:
            score = -float(np.mean(val_losses)) if val_losses else 0.0

        marker = ""
        if score >= best_score:
            best_score = score
            best_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            marker = " [NEW BEST]"

        avg_loss = running_loss / max(1, n_batches)
        ep_sec = time.perf_counter() - ep_start
        print(
            f"  [{model_label}] Epoch {epoch_idx:02d}/{total_epochs:02d} | "
            f"train_loss={avg_loss:.4f} | val_score={score:.4f} | lr={cur_lr:.2e} | "
            f"{_format_gpu_stats(device)} | {ep_sec:.1f}s{marker}",
            flush=True,
        )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    assert best_state is not None
    save_file(best_state, str(save_path))
    print(f"[{model_label}] Saved best checkpoint -> {save_path}", flush=True)
    return {
        "checkpoint_path": str(save_path),
        "sha256": _sha256_file(save_path),
        "best_val_score": round(best_score, 6),
    }


def _carve_val_holdout(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve a deterministic stratified 10% early-stopping holdout inside `train`."""
    if len(df) < 10:
        split_idx = max(1, int(0.8 * len(df)))
        return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()

    y_strs = df["y_true"].astype(int).astype(str)
    strata = (y_strs + "_" + df["fst_stratum"].astype(str)).to_numpy()
    n_val = max(1, int(np.ceil(0.10 * len(df))))

    if (pd.Series(strata).value_counts() < 2).any() or n_val < len(set(strata)):
        strata = y_strs.to_numpy()
    if (pd.Series(strata).value_counts() < 2).any() or n_val < len(set(strata)):
        split_idx = max(1, int(0.9 * len(df)))
        return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=seed)
    tr_idx, val_idx = next(splitter.split(np.arange(len(df)), strata))
    return df.iloc[tr_idx].copy(), df.iloc[val_idx].copy()


def train_track_a_models(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    artifacts_dir: str | Path = "artifacts",
    epochs_override: int | None = None,
    pretrained: bool = True,
) -> dict[str, Any]:
    """Train `track_a_baseline` and `track_a_augmented` (`dermdiff` or `reweight_only`)."""
    cfg = load_pipeline_config(config_path)
    out_dir = Path(artifacts_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    splits_text = (out_dir / "splits.json").read_text(encoding="utf-8")
    splits = SplitManifest.model_validate_json(splits_text)
    report_path = out_dir / "track_a_training_report.json"

    if not splits.track_a_enabled:
        report = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "skipped_track_a_disabled",
            "models": {},
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    records_df = pd.read_parquet(out_dir / "splits_records.parquet")
    cp_train = records_df.loc[
        (records_df["dataset_id"] == "cleanpatrick") & (records_df["split"] == "train")
    ].copy()
    train_real, es_val = _carve_val_holdout(cp_train, seed=int(cfg["seed"]))

    dermdiff_rep_path = out_dir / "dermdiff_report.json"
    dermdiff_rep = (
        json.loads(dermdiff_rep_path.read_text(encoding="utf-8"))
        if dermdiff_rep_path.is_file()
        else {}
    )
    eff_mode = str(dermdiff_rep.get("effective_augment_mode", "reweight_only"))
    dermdiff_manifest_path = out_dir / "dermdiff_manifest.parquet"

    train_base = train_real.copy()
    train_base["sample_weight"] = 1.0

    train_aug = train_real.copy()
    train_aug["sample_weight"] = 1.0
    if eff_mode == "dermdiff" and dermdiff_manifest_path.is_file():
        syn_df = pd.read_parquet(dermdiff_manifest_path)
        if not syn_df.empty:
            syn_df["sample_weight"] = 1.0
            train_aug = pd.concat([train_aug, syn_df], ignore_index=True)
        else:
            eff_mode = "reweight_only"
            train_aug["sample_weight"] = _compute_reweight_weights(
                train_aug, cap=float(cfg["reweight_max_cap"])
            )
    else:
        eff_mode = "reweight_only"
        train_aug["sample_weight"] = _compute_reweight_weights(
            train_aug, cap=float(cfg["reweight_max_cap"])
        )

    epochs = int(epochs_override) if epochs_override is not None else int(cfg["train_epochs"])
    common_kwargs = {
        "val_df": es_val,
        "backbone": str(cfg["backbone"]),
        "num_classes": int(cfg["num_classes"]),
        "image_size": int(cfg["image_size"]),
        "epochs": epochs,
        "batch_size": int(cfg["train_batch_size"]),
        "lr": float(cfg["train_lr"]),
        "weight_decay": float(cfg["train_weight_decay"]),
        "seed": int(cfg["seed"]),
        "pretrained": pretrained,
    }

    base_info = _train_single_model(
        model_label="track_a_baseline",
        train_df=train_base,
        save_path=ckpt_dir / "track_a_baseline.safetensors",
        **common_kwargs,
    )
    aug_info = _train_single_model(
        model_label=f"track_a_augmented ({eff_mode})",
        train_df=train_aug,
        save_path=ckpt_dir / "track_a_augmented.safetensors",
        **common_kwargs,
    )

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "effective_augment_mode": eff_mode,
        "models": {
            "track_a_baseline": {**base_info, "augment_mode": None},
            "track_a_augmented": {**aug_info, "augment_mode": eff_mode},
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Track A baseline and debiased classifiers.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    train_track_a_models(
        config_path=args.config,
        artifacts_dir=args.artifacts_dir,
        epochs_override=args.epochs,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
