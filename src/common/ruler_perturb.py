"""Synthetic dermoscopic ruler perturbation and unseen OOD ink-circle probe."""

from typing import Literal

import cv2
import numpy as np


def _draw_ruler_bar(
    canvas: np.ndarray,
    position: str,
    scale: float,
    thickness: int,
    bar_color: tuple[int, int, int],
    tick_color: tuple[int, int, int],
    tick_step: int,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Draw an oriented synthetic ruler with millimeter tick marks onto an RGB image."""
    height, width = canvas.shape[:2]
    margin = max(6, int(round(0.05 * min(height, width))))
    length = max(20, int(round(scale * min(height, width))))

    if position == "bottom_right":
        p1 = (max(margin, width - margin - length), height - margin - thickness // 2)
        p2 = (width - margin, height - margin - thickness // 2)
        tick_dir = -1
    elif position == "bottom_left":
        p1 = (margin, height - margin - thickness // 2)
        p2 = (min(width - margin, margin + length), height - margin - thickness // 2)
        tick_dir = -1
    elif position == "top_right":
        p1 = (max(margin, width - margin - length), margin + thickness // 2)
        p2 = (width - margin, margin + thickness // 2)
        tick_dir = 1
    elif position == "top_left":
        p1 = (margin, margin + thickness // 2)
        p2 = (min(width - margin, margin + length), margin + thickness // 2)
        tick_dir = 1
    else:
        raise ValueError(f"Unsupported ruler position: {position}")

    overlay = np.zeros_like(canvas)
    mask = np.zeros((height, width), dtype=np.uint8)
    cx = 0.5 * (p1[0] + p2[0])
    cy = 0.5 * (p1[1] + p2[1])

    cv2.line(overlay, p1, p2, bar_color, thickness=thickness, lineType=cv2.LINE_AA)
    cv2.line(mask, p1, p2, 255, thickness=thickness)

    tick_span = max(3, thickness // 2)
    x_start, x_end = sorted((p1[0], p2[0]))
    for idx, x in enumerate(range(x_start + 2, x_end - 1, max(3, tick_step))):
        t_len = tick_span + (2 if idx % 5 == 0 else 0)
        tp1 = (x, p1[1])
        tp2 = (x, p1[1] + tick_dir * t_len)
        cv2.line(overlay, tp1, tp2, tick_color, thickness=1, lineType=cv2.LINE_AA)
        cv2.line(mask, tp1, tp2, 255, thickness=1)

    if abs(angle_deg) > 1e-3:
        rot = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
        overlay = cv2.warpAffine(overlay, rot, (width, height), flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(mask, rot, (width, height), flags=cv2.INTER_NEAREST)

    out = canvas.copy()
    mask_bool = mask > 0
    out[mask_bool] = overlay[mask_bool]
    return out


def apply_synthetic_ruler(
    image_rgb: np.ndarray,
    seed: int = 42,
    position: Literal["bottom_right", "bottom_left", "top_right", "top_left"] = "bottom_right",
    scale: float = 0.45,
    randomized: bool = False,
) -> np.ndarray:
    """Overlay a synthetic surgical ruler on a `224x224` post-resize uint8 RGB image.

    Used strictly before tensor normalization (`get_tensor_norm_transform()`).
    `randomized=False` yields deterministic geometry for held-out Shortcut Reliance evaluation
    and UI sliders; `randomized=True` varies placement, scale, polarity, ticks, and rotation
    for counterfactual debiasing fine-tuning.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {image_rgb.shape}")

    if not randomized:
        return _draw_ruler_bar(
            canvas=image_rgb,
            position=position,
            scale=scale,
            thickness=10,
            bar_color=(24, 24, 24),
            tick_color=(235, 235, 235),
            tick_step=6,
            angle_deg=0.0,
        )

    rng = np.random.default_rng(seed)
    chosen_pos = str(rng.choice(["bottom_right", "bottom_left", "top_right", "top_left"]))
    chosen_scale = float(rng.uniform(0.20, 0.65))
    chosen_thickness = int(rng.integers(6, 15))
    chosen_step = int(rng.integers(4, 10))
    chosen_angle = float(rng.uniform(-18.0, 18.0))
    dark_mode = bool(rng.integers(0, 2))
    bar_color = (22, 22, 22) if dark_mode else (238, 238, 232)
    tick_color = (232, 232, 232) if dark_mode else (28, 28, 28)

    return _draw_ruler_bar(
        canvas=image_rgb,
        position=chosen_pos,
        scale=chosen_scale,
        thickness=chosen_thickness,
        bar_color=bar_color,
        tick_color=tick_color,
        tick_step=chosen_step,
        angle_deg=chosen_angle,
    )


def apply_ink_circle_probe(image_rgb: np.ndarray, seed: int = 42) -> np.ndarray:
    """Apply an unseen OOD dermoscopic border ink-circle & subtle vignette probe.

    Distinct in shape from linear ruler bars (`apply_synthetic_ruler`), used strictly
    at held-out evaluation time to test OOD shortcut generalization (`ood_distractor_acc_drop`).
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {image_rgb.shape}")

    height, width = image_rgb.shape[:2]
    rng = np.random.default_rng(seed)
    out = image_rgb.copy()

    # Outer dermoscope aperture vignette + off-center surgical skin-marker ink ring
    center_x = int(round(width * float(rng.uniform(0.45, 0.55))))
    center_y = int(round(height * float(rng.uniform(0.45, 0.55))))
    radius = int(round(min(height, width) * 0.42))
    cv2.circle(out, (center_x, center_y), radius, (35, 30, 110), thickness=4, lineType=cv2.LINE_AA)

    y_coords, x_coords = np.ogrid[:height, :width]
    dist = np.sqrt((x_coords - width / 2.0) ** 2 + (y_coords - height / 2.0) ** 2)
    outer_vignette = dist > (0.48 * min(height, width))
    out[outer_vignette] = (out[outer_vignette].astype(np.float32) * 0.35).astype(np.uint8)
    return out
