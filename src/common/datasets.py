"""Single-source raw dataset loading, filtering, deduplication, and heuristic helpers."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.contracts.schemas import FstStratum

PAD_MALIGNANT_DX = {"BCC", "SCC", "MEL"}
PAD_NON_MALIGNANT_DX = {"NEV", "SEK"}
PAD_EXCLUDED_DX = {"ACK"}

ISIC_MALIGNANT_DX = ("MEL", "BCC")
ISIC_NON_MALIGNANT_DX = ("NV", "BKL", "DF", "VASC")
ISIC_EXCLUDED_DX = ("AKIEC",)


def map_fst_to_stratum(fst_val: Any) -> FstStratum:
    """Map raw integer/float Fitzpatrick Skin Type values (1..6) to reporting strata.

    Args:
        fst_val: Raw Fitzpatrick value (numeric, string, NaN, None, or -1 sentinel).

    Returns:
        Normalized FstStratum enum value.
    """
    if fst_val is None or pd.isna(fst_val):
        return FstStratum.MISSING
    try:
        numeric = int(float(fst_val))
    except (TypeError, ValueError):
        return FstStratum.MISSING

    if numeric in (1, 2):
        return FstStratum.I_II
    if numeric in (3, 4):
        return FstStratum.III_IV
    if numeric in (5, 6):
        return FstStratum.V_VI
    return FstStratum.MISSING


def deduplicate_cleanpatrick_df(joined_df: pd.DataFrame) -> pd.DataFrame:
    """Apply CleanPatrick clinical filters and singleton-safe near-duplicate collapse.

    Rows with `nd_clique < 0` or `NaN` are isolated as unique singletons so unrelated
    images are never collapsed together. Positive/zero `nd_clique` clusters keep the
    row with the lexicographically smallest `md5hash`.

    Args:
        joined_df: Table already left-joined on `md5hash` containing `fitzpatrick`,
            `off_topic_sample`, `label_error`, `three_partition_label`, `label`, and
            `nd_clique`.

    Returns:
        Filtered, deduplicated DataFrame with `y_true`, `fst_stratum`, and
        `patient_or_cluster_id`.
    """
    df = joined_df.copy()
    df["md5hash"] = df["md5hash"].astype(str)
    df["fitzpatrick"] = pd.to_numeric(df["fitzpatrick"], errors="coerce")
    df["off_topic_sample"] = pd.to_numeric(df["off_topic_sample"], errors="coerce").fillna(1)
    df["label_error"] = pd.to_numeric(df["label_error"], errors="coerce").fillna(1)
    df["three_partition_norm"] = df["three_partition_label"].astype(str).str.strip().str.lower()
    df["label_norm"] = df["label"].astype(str).str.strip().str.lower()

    mask = (
        df["fitzpatrick"].between(1, 6)
        & (df["off_topic_sample"] == 0)
        & (df["label_error"] == 0)
        & df["three_partition_norm"].isin(["benign", "malignant"])
        & (df["label_norm"] != "actinic keratosis")
    )
    filtered = df.loc[mask].copy()
    if filtered.empty:
        filtered["y_true"] = pd.Series(dtype="int64")
        filtered["fst_stratum"] = pd.Series(dtype="object")
        filtered["patient_or_cluster_id"] = pd.Series(dtype="object")
        return filtered

    clique_num = pd.to_numeric(filtered["nd_clique"], errors="coerce")
    is_cluster = clique_num.notna() & (clique_num >= 0)

    cluster_ids = np.where(
        is_cluster,
        "clique_" + clique_num.fillna(-1).astype(int).astype(str),
        "singleton_" + filtered["md5hash"],
    )
    filtered["patient_or_cluster_id"] = cluster_ids
    filtered = filtered.sort_values("md5hash", kind="mergesort")
    deduped = filtered.drop_duplicates(subset=["patient_or_cluster_id"], keep="first").copy()

    deduped["y_true"] = (deduped["three_partition_norm"] == "malignant").astype(int)
    deduped["fst_stratum"] = deduped["fitzpatrick"].map(lambda val: map_fst_to_stratum(val).value)
    return deduped.reset_index(drop=True)


def resolve_fitzpatrick_image_path(raw_fitzpatrick_dir: Path, md5hash: str) -> Path | None:
    """Resolve `images/{md5hash}.jpg` (or `.png` fallback) inside `raw_fitzpatrick_dir`."""
    images_dir = raw_fitzpatrick_dir / "images"
    for ext in (".jpg", ".jpeg", ".png"):
        candidate = images_dir / f"{md5hash}{ext}"
        if candidate.is_file():
            return candidate
        flat_candidate = raw_fitzpatrick_dir / f"{md5hash}{ext}"
        if flat_candidate.is_file():
            return flat_candidate
    return None


def load_cleanpatrick_dataframe(
    raw_fitzpatrick_dir: str | Path,
    cleanpatrick_loader: Callable[[], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Load `CleanPatrick` annotations left-joined with `fitzpatrick17k.csv` and image paths.

    Args:
        raw_fitzpatrick_dir: Local directory holding `fitzpatrick17k.csv` and `images/`.
        cleanpatrick_loader: Optional override callable returning raw CleanPatrick rows.

    Returns:
        Deduplicated DataFrame with verified `image_relpath` column when files exist.
    """
    raw_dir = Path(raw_fitzpatrick_dir)
    csv_path = raw_dir / "fitzpatrick17k.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing Fitzpatrick17k metadata CSV: {csv_path}")

    if cleanpatrick_loader is None:
        from datasets import load_dataset

        hf_ds = load_dataset(
            "Digital-Dermatology/CleanPatrick",
            "Combined Annotations",
            split="test",
        )
        cp_df = hf_ds.to_pandas()
    else:
        cp_df = cleanpatrick_loader()

    f17_df = pd.read_csv(csv_path)
    if "md5hash" not in cp_df.columns or "md5hash" not in f17_df.columns:
        raise ValueError("Both CleanPatrick and fitzpatrick17k.csv must contain 'md5hash'.")

    f17_cols = [
        col
        for col in ["md5hash", "three_partition_label", "label", "url"]
        if col in f17_df.columns
    ]
    # Avoid duplicating three_partition_label/label if already present in custom loader frames.
    right_cols = [
        col
        for col in f17_cols
        if col == "md5hash" or col not in cp_df.columns
    ]
    joined = cp_df.merge(f17_df[right_cols].drop_duplicates("md5hash"), on="md5hash", how="left")
    deduped = deduplicate_cleanpatrick_df(joined)
    deduped["image_relpath"] = deduped["md5hash"].map(
        lambda h: (
            str(path)
            if (path := resolve_fitzpatrick_image_path(raw_dir, str(h))) is not None
            else ""
        )
    )
    return deduped


def _resolve_pad_image_path(raw_dir: Path, img_id: str) -> str:
    """Resolve `PAD-UFES-20` `img_id` across `imgs_part_1..3` or direct directory."""
    search_roots = [
        raw_dir / "imgs_part_1",
        raw_dir / "imgs_part_2",
        raw_dir / "imgs_part_3",
        raw_dir / "images",
        raw_dir,
    ]
    for root in search_roots:
        if not root.is_dir():
            continue
        direct = root / img_id
        if direct.is_file():
            return str(direct)
        for ext in (".png", ".jpg", ".jpeg"):
            candidate = root / f"{img_id}{ext}"
            if candidate.is_file():
                return str(candidate)
    return ""


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_pad_ufes_dataframe(raw_pad_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load `PAD-UFES-20` into primary binary lesions and separate `ACK` sensitivity rows.

    Args:
        raw_pad_dir: Directory containing `metadata.csv` and `imgs_part_1..3/`.

    Returns:
        Tuple of `(primary_df, ack_df)` grouped with `patient_or_cluster_id` and `fst_stratum`.
    """
    raw_dir = Path(raw_pad_dir)
    meta_path = raw_dir / "metadata.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing PAD-UFES-20 metadata CSV: {meta_path}")

    df = pd.read_csv(meta_path).copy()
    df["diagnostic_upper"] = df["diagnostic"].astype(str).str.strip().str.upper()
    df["patient_or_cluster_id"] = "pad_patient_" + df["patient_id"].astype(str).str.strip()
    fst_col = "fitspatrick" if "fitspatrick" in df.columns else "fitzpatrick"
    df["fst_raw"] = df[fst_col].where(df[fst_col].notna(), None).astype(object)
    df["fst_stratum"] = df[fst_col].map(lambda v: map_fst_to_stratum(v).value)
    df["biopsed"] = df["biopsed"].map(_parse_bool) if "biopsed" in df.columns else False
    df["image_relpath"] = (
        df["img_id"].astype(str).map(lambda img: _resolve_pad_image_path(raw_dir, img))
    )

    primary_mask = df["diagnostic_upper"].isin(PAD_MALIGNANT_DX | PAD_NON_MALIGNANT_DX)
    primary = df.loc[primary_mask].copy().reset_index(drop=True)
    primary["y_true"] = primary["diagnostic_upper"].isin(PAD_MALIGNANT_DX).astype(int)

    ack_df = df.loc[df["diagnostic_upper"].isin(PAD_EXCLUDED_DX)].copy().reset_index(drop=True)
    ack_df["y_true"] = None
    return primary, ack_df


def detect_border_ruler_heuristic(
    image_rgb: np.ndarray,
    border_frac: float = 0.20,
    v_thresh: int = 60,
    area_thresh: float = 0.12,
    min_aspect_ratio: float = 4.0,
) -> tuple[bool, np.ndarray]:
    """Detect dark ruler/scale markings in the outer 20% border of a dermoscopic image.

    Flags an image when HSV dark pixels (`V < v_thresh`) inside the outer 20% border
    cover more than `area_thresh` (12%) of the border band and contain at least one
    elongated connected component with aspect ratio `>= min_aspect_ratio` (`4.0`).

    Args:
        image_rgb: HxWx3 uint8 RGB array.
        border_frac: Border thickness ratio per edge (default `0.20`).
        v_thresh: HSV Value upper threshold for dark ruler pixels (`60`).
        area_thresh: Minimum dark fraction of total border area (`0.12`).
        min_aspect_ratio: Minimum elongated connected-component aspect ratio (`4.0`).

    Returns:
        `(has_ruler, binary_mask_uint8)` where `binary_mask_uint8` marks detected dark
        border components (`0` / `255`) usable directly for Telea inpainting fallback.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {image_rgb.shape}")

    height, width = image_rgb.shape[:2]
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    v_channel = hsv[:, :, 2]

    border_mask = np.zeros((height, width), dtype=bool)
    bh = max(1, int(round(height * border_frac)))
    bw = max(1, int(round(width * border_frac)))
    border_mask[:bh, :] = True
    border_mask[-bh:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    dark_border = border_mask & (v_channel < v_thresh)
    dark_area_ratio = float(dark_border.sum()) / float(border_mask.sum())

    binary_mask = (dark_border.astype(np.uint8)) * 255
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

    has_elongated_component = False
    for label_idx in range(1, num_labels):
        comp_w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        if comp_w <= 0 or comp_h <= 0:
            continue
        aspect = max(comp_w / comp_h, comp_h / comp_w)
        if aspect >= min_aspect_ratio:
            has_elongated_component = True
            break

    has_ruler = (dark_area_ratio > area_thresh) and has_elongated_component
    return has_ruler, binary_mask


def load_isic_2018_dataframe(
    raw_isic_dir: str | Path,
    ruler_labels_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Load `ISIC 2018 Task 3` images joined with `lesion_id` groupings and binary labels.

    Maps `{MEL, BCC} -> 1`, `{NV, BKL, DF, VASC} -> 0`, and excludes precancerous `AKIEC`.

    Args:
        raw_isic_dir: Root directory containing ISIC 2018 Task 3 CSVs and images.
        ruler_labels_csv: Optional path to external or heuristic ruler CSV (`image`,
            `has_ruler_shortcut`).

    Returns:
        DataFrame with `sample_id`, `patient_or_cluster_id`, `y_true`, `diagnostic_raw`,
        `image_relpath`, and `has_ruler_shortcut`.
    """
    raw_dir = Path(raw_isic_dir)
    gt_path = raw_dir / "ISIC2018_Task3_Training_GroundTruth.csv"
    group_path = raw_dir / "ISIC2018_Task3_Training_LesionGroupings.csv"
    if not gt_path.is_file():
        raise FileNotFoundError(f"Missing ISIC 2018 ground-truth CSV: {gt_path}")
    if not group_path.is_file():
        raise FileNotFoundError(f"Missing ISIC 2018 lesion groupings CSV: {group_path}")

    gt_df = pd.read_csv(gt_path)
    group_df = pd.read_csv(group_path)
    merged = gt_df.merge(group_df[["image", "lesion_id"]], on="image", how="inner")

    all_dx_cols = list(ISIC_MALIGNANT_DX + ISIC_NON_MALIGNANT_DX + ISIC_EXCLUDED_DX)
    present_cols = [col for col in all_dx_cols if col in merged.columns]
    if not present_cols:
        raise ValueError(f"No expected ISIC diagnosis columns found in {gt_path}")

    merged["diagnostic_raw"] = merged[present_cols].idxmax(axis=1)
    valid_dx = set(ISIC_MALIGNANT_DX) | set(ISIC_NON_MALIGNANT_DX)
    filtered = merged.loc[merged["diagnostic_raw"].isin(valid_dx)].copy().reset_index(drop=True)
    filtered["sample_id"] = filtered["image"].astype(str)
    filtered["patient_or_cluster_id"] = "isic_lesion_" + filtered["lesion_id"].astype(str)
    filtered["y_true"] = filtered["diagnostic_raw"].isin(ISIC_MALIGNANT_DX).astype(int)

    def _find_isic_img(image_id: str) -> str:
        for base in (raw_dir / "ISIC2018_Task3_Training_Input", raw_dir / "images", raw_dir):
            candidate = base / f"{image_id}.jpg"
            if candidate.is_file():
                return str(candidate)
        return ""

    filtered["image_relpath"] = filtered["sample_id"].map(_find_isic_img)

    if ruler_labels_csv is not None and Path(ruler_labels_csv).is_file():
        r_df = pd.read_csv(ruler_labels_csv)
        id_col = "image" if "image" in r_df.columns else "sample_id"
        flag_col = "has_ruler_shortcut" if "has_ruler_shortcut" in r_df.columns else "shortcut"
        lookup = dict(zip(r_df[id_col].astype(str), r_df[flag_col].astype(bool), strict=False))
        filtered["has_ruler_shortcut"] = filtered["sample_id"].map(lookup)
    else:
        filtered["has_ruler_shortcut"] = None

    return filtered
