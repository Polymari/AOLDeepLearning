"""Disjoint split checks, binary/fairness metrics, CIs, and joint threshold search."""

from collections.abc import Callable, Iterable, Sequence

import numpy as np
from scipy.stats import beta

from src.contracts.schemas import ThresholdProfile


def verify_disjoint_splits(
    split_to_groups: dict[str, Iterable[str]],
    raise_on_overlap: bool = False,
) -> bool:
    """Check pairwise zero overlap of patient/cluster identifiers across splits.

    Args:
        split_to_groups: Mapping from split name to cluster/patient IDs.
        raise_on_overlap: Raise `ValueError` listing overlapping IDs if `True`.

    Returns:
        `True` when all split cluster sets are pairwise disjoint, otherwise `False`.
    """
    split_names = list(split_to_groups.keys())
    group_sets = {name: set(ids) for name, ids in split_to_groups.items()}

    overlaps: list[str] = []
    for idx, left in enumerate(split_names):
        for right in split_names[idx + 1 :]:
            shared = group_sets[left] & group_sets[right]
            if shared:
                sample_ids = sorted(shared)[:5]
                overlaps.append(f"{left} vs {right}: {len(shared)} shared ({sample_ids})")

    if overlaps:
        if raise_on_overlap:
            raise ValueError("Cluster overlap detected across splits: " + "; ".join(overlaps))
        return False
    return True


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
) -> dict[str, float]:
    """Compute TPR, FPR, accuracy, and specificity with NaN safety on zero denominators."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.size == 0 or yp.size == 0:
        return {
            "tpr": float("nan"),
            "fpr": float("nan"),
            "accuracy": float("nan"),
            "specificity": float("nan"),
        }

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))

    pos = tp + fn
    neg = fp + tn
    tpr = float(tp / pos) if pos > 0 else float("nan")
    fpr = float(fp / neg) if neg > 0 else float("nan")
    specificity = float(tn / neg) if neg > 0 else float("nan")
    accuracy = float((tp + tn) / yt.size)
    return {
        "tpr": tpr,
        "fpr": fpr,
        "accuracy": accuracy,
        "specificity": specificity,
    }


def compute_subgroup_fairness(
    stratum_metrics: dict[str, dict[str, float]],
    strata_order: Sequence[str] = ("I-II", "III-IV", "V-VI"),
) -> dict[str, float]:
    """Compute EOD, delta_FPR, and Equalized Odds Gap across valid strata."""
    tprs = [
        float(stratum_metrics[s]["tpr"])
        for s in strata_order
        if s in stratum_metrics and np.isfinite(stratum_metrics[s]["tpr"])
    ]
    fprs = [
        float(stratum_metrics[s]["fpr"])
        for s in strata_order
        if s in stratum_metrics and np.isfinite(stratum_metrics[s]["fpr"])
    ]
    if len(tprs) < 2 or len(fprs) < 2:
        return {
            "eod": float("nan"),
            "delta_fpr": float("nan"),
            "equalized_odds_gap": float("nan"),
        }

    eod = float(max(tprs) - min(tprs))
    delta_fpr = float(max(fprs) - min(fprs))
    return {
        "eod": eod,
        "delta_fpr": delta_fpr,
        "equalized_odds_gap": float(max(eod, delta_fpr)),
    }


def clopper_pearson_ci(
    successes: int,
    trials: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute exact two-sided Clopper-Pearson binomial confidence interval."""
    if trials <= 0:
        return (float("nan"), float("nan"))
    low = 0.0 if successes <= 0 else float(beta.ppf(alpha / 2.0, successes, trials - successes + 1))
    high = (
        1.0
        if successes >= trials
        else float(beta.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes))
    )
    return (low, high)


def patient_clustered_bootstrap_ci(
    y_true: Sequence[int] | np.ndarray,
    y_pred_or_prob: Sequence[float] | np.ndarray,
    cluster_ids: Sequence[str] | np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute patient/cluster-resampled percentile bootstrap CI, dropping NaN draws."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred_or_prob)
    clusters = np.asarray(cluster_ids)
    if yt.size == 0:
        return (float("nan"), float("nan"))

    unique_clusters, inverse = np.unique(clusters, return_inverse=True)
    cluster_indices = [np.where(inverse == idx)[0] for idx in range(len(unique_clusters))]
    rng = np.random.default_rng(seed)

    draws: list[float] = []
    n_clusters = len(cluster_indices)
    for _ in range(n_boot):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        row_idx = np.concatenate([cluster_indices[c] for c in sampled])
        val = float(metric_fn(yt[row_idx], yp[row_idx]))
        if np.isfinite(val):
            draws.append(val)

    if not draws:
        return (float("nan"), float("nan"))
    arr = np.asarray(draws, dtype=float)
    low = float(np.percentile(arr, 100.0 * alpha / 2.0))
    high = float(np.percentile(arr, 100.0 * (1.0 - alpha / 2.0)))
    return (low, high)


def _vectorized_rates_over_grid(
    yt: np.ndarray,
    probs: np.ndarray,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(tpr_vec, fpr_vec, spec_vec)` across threshold grid candidates."""
    preds = probs[:, None] >= grid[None, :]
    pos_mask = yt == 1
    neg_mask = yt == 0
    pos_total = int(pos_mask.sum())
    neg_total = int(neg_mask.sum())

    if pos_total > 0:
        tpr = preds[pos_mask].sum(axis=0).astype(float) / pos_total
    else:
        tpr = np.full(grid.shape, np.nan, dtype=float)

    if neg_total > 0:
        fpr = preds[neg_mask].sum(axis=0).astype(float) / neg_total
        spec = 1.0 - fpr
    else:
        fpr = np.full(grid.shape, np.nan, dtype=float)
        spec = np.full(grid.shape, np.nan, dtype=float)

    return tpr, fpr, spec


def search_thresholds_joint(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    strata: Sequence[str] | np.ndarray,
    base_model_id: str,
    grid_step: float = 0.05,
    min_tpr: float = 0.70,
    min_spec: float = 0.70,
    min_floor: float = 0.50,
    strata_order: tuple[str, str, str] = ("I-II", "III-IV", "V-VI"),
) -> ThresholdProfile:
    """Fit global Youden threshold and joint 3-stratum thresholds on `val_calib`.

    Searches discrete `0.05` steps across `[0.05..0.95]` (`19^3 = 6,859` vectorized
    NumPy triplets) over `("I-II", "III-IV", "V-VI")` minimizing
    `Equalized Odds Gap = max(EOD, delta_FPR)` subject to `TPR_g >= min_tpr` and
    `specificity_g >= min_spec`. If infeasible, relaxes both floors jointly by `0.05`
    down to `min_floor` (`0.50`), then falls back to unconstrained `argmin`. All ties
    break by minimum L1 distance to `(tau_global, tau_global, tau_global)`.
    """
    yt = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_prob, dtype=float)
    strata_arr = np.asarray([str(s) for s in strata])

    grid = np.round(np.arange(grid_step, 1.0 - 1e-9, grid_step), 4)
    if grid.size == 0:
        raise ValueError("Threshold grid is empty.")

    global_tpr, _, global_spec = _vectorized_rates_over_grid(yt, probs, grid)
    youden = global_tpr + global_spec - 1.0
    if np.all(np.isnan(youden)):
        tau_global = 0.50
    else:
        max_j = float(np.nanmax(youden))
        candidates = np.where(np.isclose(youden, max_j, atol=1e-12))[0]
        best_global_idx = candidates[int(np.argmin(np.abs(grid[candidates] - 0.50)))]
        tau_global = float(grid[best_global_idx])

    rates = []
    for stratum in strata_order:
        mask = strata_arr == stratum
        if not np.any(mask):
            raise ValueError(f"Stratum '{stratum}' has zero samples in val_calib.")
        rates.append(_vectorized_rates_over_grid(yt[mask], probs[mask], grid))

    t0, f0, s0 = rates[0]
    t1, f1, s1 = rates[1]
    t2, f2, s2 = rates[2]

    # Broadcast across the full (M, M, M) triplet lattice cleanly.
    m = grid.size
    t0_b = np.broadcast_to(t0[:, None, None], (m, m, m))
    t1_b = np.broadcast_to(t1[None, :, None], (m, m, m))
    t2_b = np.broadcast_to(t2[None, None, :], (m, m, m))
    f0_b = np.broadcast_to(f0[:, None, None], (m, m, m))
    f1_b = np.broadcast_to(f1[None, :, None], (m, m, m))
    f2_b = np.broadcast_to(f2[None, None, :], (m, m, m))
    s0_b = np.broadcast_to(s0[:, None, None], (m, m, m))
    s1_b = np.broadcast_to(s1[None, :, None], (m, m, m))
    s2_b = np.broadcast_to(s2[None, None, :], (m, m, m))

    eod_grid = np.maximum(np.maximum(t0_b, t1_b), t2_b) - np.minimum(np.minimum(t0_b, t1_b), t2_b)
    dfpr_grid = np.maximum(np.maximum(f0_b, f1_b), f2_b) - np.minimum(np.minimum(f0_b, f1_b), f2_b)
    gap_grid = np.maximum(eod_grid, dfpr_grid)

    l1_grid = (
        np.abs(grid[:, None, None] - tau_global)
        + np.abs(grid[None, :, None] - tau_global)
        + np.abs(grid[None, None, :] - tau_global)
    )

    chosen_mask: np.ndarray | None = None
    floor = min(min_tpr, min_spec)
    # Step down jointly by `grid_step` from floor=min(min_tpr, min_spec) to min_floor.
    tpr_floor = min_tpr
    spec_floor = min_spec
    steps = int(round((floor - min_floor) / grid_step)) + 1
    for _ in range(max(1, steps)):
        feasible = (
            (t0_b >= tpr_floor - 1e-12)
            & (t1_b >= tpr_floor - 1e-12)
            & (t2_b >= tpr_floor - 1e-12)
            & (s0_b >= spec_floor - 1e-12)
            & (s1_b >= spec_floor - 1e-12)
            & (s2_b >= spec_floor - 1e-12)
            & np.isfinite(gap_grid)
        )
        if np.any(feasible):
            chosen_mask = feasible
            break
        tpr_floor = round(tpr_floor - grid_step, 4)
        spec_floor = round(spec_floor - grid_step, 4)

    if chosen_mask is None:
        chosen_mask = np.isfinite(gap_grid)

    if not np.any(chosen_mask):
        best_thresholds = {s: tau_global for s in strata_order}
    else:
        masked_gap = np.where(chosen_mask, gap_grid, np.inf)
        min_gap = float(np.min(masked_gap))
        tie_mask = chosen_mask & np.isclose(gap_grid, min_gap, atol=1e-12)
        masked_l1 = np.where(tie_mask, l1_grid, np.inf)
        flat_idx = int(np.argmin(masked_l1))
        i0, i1, i2 = np.unravel_index(flat_idx, gap_grid.shape)
        best_thresholds = {
            strata_order[0]: float(grid[i0]),
            strata_order[1]: float(grid[i1]),
            strata_order[2]: float(grid[i2]),
        }

    return ThresholdProfile(
        base_model_id=base_model_id,
        calibration_method="joint_grid_search",
        calibration_split="val_calib",
        thresholds_by_stratum=best_thresholds,
        global_threshold=tau_global,
    )
