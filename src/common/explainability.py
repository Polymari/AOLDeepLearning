"""Grad-CAM saliency helper targeting final ConvNeXt spatial blocks."""

import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def _resolve_target_layer(model: nn.Module, target_layer: nn.Module | None) -> nn.Module:
    if target_layer is not None:
        return target_layer
    stages = getattr(model, "stages", None)
    if stages is not None and len(stages) > 0:
        last_stage = stages[-1]
        blocks = getattr(last_stage, "blocks", None)
        if blocks is not None and len(blocks) > 0:
            return blocks[-1]
        return last_stage
    raise ValueError(
        "Could not resolve ConvNeXt 'model.stages[-1].blocks[-1]' target layer; "
        "pass target_layer explicitly."
    )


def compute_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int = 1,
    target_layer: nn.Module | None = None,
) -> np.ndarray:
    """Compute a normalized `[0, 1]` `HxW` float32 Grad-CAM saliency map.

    Executes cleanly with gradients enabled (`with GradCAM(...) as cam:`) over
    2-class logits without wrapping in `torch.no_grad()`.

    Args:
        model: Trained 2-class PyTorch classification model.
        input_tensor: Input image tensor with shape `(1, C, H, W)` or `(C, H, W)`.
        target_class: Output class index (`1` for Malignant by default).
        target_layer: Optional override convolutional layer.

    Returns:
        2D float32 numpy array with values in `[0.0, 1.0]`.
    """
    model.eval()
    tensor = input_tensor.unsqueeze(0) if input_tensor.ndim == 3 else input_tensor
    if tensor.ndim != 4:
        raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(tensor.shape)}")

    device = next(model.parameters()).device
    tensor = tensor.to(device).requires_grad_(True)
    layer = _resolve_target_layer(model, target_layer)

    with GradCAM(model=model, target_layers=[layer]) as cam:
        grayscale_cam = cam(
            input_tensor=tensor,
            targets=[ClassifierOutputTarget(target_class)],
        )

    heatmap = np.asarray(grayscale_cam[0], dtype=np.float32)
    heatmap = np.clip(heatmap, 0.0, 1.0)
    return heatmap
