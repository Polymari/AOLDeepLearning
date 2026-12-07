"""Shared resize, normalization, and training/evaluation image transforms."""

from typing import Literal

from torchvision import transforms

from src.contracts.schemas import Modality

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_base_resize_transform(
    size: int = 224,
    crop_mode: Literal["center_crop", "resize_only"] = "center_crop",
) -> transforms.Compose:
    """Return PIL geometry-only resize/crop transform prior to uint8 perturbations.

    ISIC dermoscopy uses direct `Resize((size, size))` (`"resize_only"`) so physical
    rulers near image borders are never cropped away. Clinical photographs use
    `Resize(256)` followed by `CenterCrop(size)`.
    """
    if crop_mode == "resize_only":
        return transforms.Compose([transforms.Resize((size, size))])
    if crop_mode == "center_crop":
        resize_short = round(size * 256 / 224)
        return transforms.Compose([transforms.Resize(resize_short), transforms.CenterCrop(size)])
    raise ValueError(f"Unsupported crop_mode: {crop_mode}")


def get_tensor_norm_transform() -> transforms.Compose:
    """Convert uint8 RGB / PIL images into ImageNet-normalized float32 tensors."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transform(
    size: int = 224,
    crop_mode: Literal["center_crop", "resize_only"] = "center_crop",
) -> transforms.Compose:
    """Return full deterministic evaluation transform composing resize and normalization."""
    base = get_base_resize_transform(size=size, crop_mode=crop_mode)
    norm = get_tensor_norm_transform()
    return transforms.Compose([*base.transforms, *norm.transforms])


def get_train_transform(
    size: int = 224,
    modality: Modality | str = Modality.CLINICAL_PHOTO,
) -> transforms.Compose:
    """Return modality-appropriate training transform without chromaticity jitter."""
    resolved = Modality(modality) if isinstance(modality, str) else modality
    crop_mode: Literal["center_crop", "resize_only"] = (
        "resize_only" if resolved == Modality.DERMOSCOPIC else "center_crop"
    )
    base = get_base_resize_transform(size=size, crop_mode=crop_mode)
    norm = get_tensor_norm_transform()
    return transforms.Compose(
        [
            *base.transforms,
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            *norm.transforms,
        ]
    )
