
from __future__ import annotations

from typing import Dict, Optional, Tuple

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2


def build_train_transforms(
    image_size: int = 512,
    horizontal_flip_p: float = 0.5,
    vertical_flip_p: float = 0.3,
    rotate_limit: int = 15,
    rotate_p: float = 0.4,
    brightness_contrast_p: float = 0.3,
    gaussian_blur_p: float = 0.2,
    gaussian_blur_sigma: Tuple[float, float] = (0.5, 1.5),
    elastic_transform_p: float = 0.2,
    grid_distortion_p: float = 0.15,
) -> A.Compose:

    return A.Compose(
        [
            A.HorizontalFlip(p=horizontal_flip_p),
            A.VerticalFlip(p=vertical_flip_p),
            A.Rotate(
                limit=rotate_limit,
                border_mode=0,   
                p=rotate_p,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=brightness_contrast_p,
            ),
            A.GaussianBlur(
                blur_limit=(3, 7),
                sigma_limit=gaussian_blur_sigma,
                p=gaussian_blur_p,
            ),
            A.ElasticTransform(
                alpha=50,
                sigma=5,
                p=elastic_transform_p,
            ),
            A.GridDistortion(num_steps=5, distort_limit=0.2, p=grid_distortion_p),
        ],
        additional_targets={"mask": "mask"},
    )


def build_val_transforms() -> A.Compose:
    """Validation/test transforms: no stochastic operations."""
    return A.Compose([], additional_targets={"mask": "mask"})


def apply_transforms(
    image: np.ndarray,
    mask: Optional[np.ndarray],
    transform: A.Compose,
) -> Dict[str, np.ndarray]:
    """Apply albumentations transform to image and optionally mask."""
    if mask is not None:
        result = transform(image=image, mask=mask)
        return {"image": result["image"], "mask": result["mask"]}
    result = transform(image=image)
    return {"image": result["image"]}
