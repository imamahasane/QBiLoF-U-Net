
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut

    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False

MEAN: float = 0.485
STD: float = 0.229


def load_dicom(path: Union[str, Path]) -> np.ndarray:
    """Load a DICOM file and apply VOI LUT for proper window/level mapping.

    Returns:
        uint16 or float32 pixel array (H, W)
    """
    if not PYDICOM_AVAILABLE:
        raise ImportError("pydicom is required to load DICOM files: pip install pydicom")
    ds = pydicom.dcmread(str(path))
    arr = apply_voi_lut(ds.pixel_array.astype(np.float32), ds)
    
    if hasattr(ds, "PhotometricInterpretation") and ds.PhotometricInterpretation == "MONOCHROME1":
        arr = arr.max() - arr
    return arr


def load_image(path: Union[str, Path]) -> np.ndarray:
    """Load an image from PNG/JPEG/TIFF path as float32 grayscale array."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img.astype(np.float32)


def load_mask(path: Union[str, Path]) -> np.ndarray:
    """Load a binary segmentation mask as uint8 (0 or 1)."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    return (mask > 127).astype(np.uint8)


def resize(
    image: np.ndarray,
    size: Tuple[int, int] = (512, 512),
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    return cv2.resize(image, size[::-1], interpolation=interpolation)


def resize_mask(
    mask: np.ndarray,
    size: Tuple[int, int] = (512, 512),
) -> np.ndarray:
    
    return cv2.resize(mask, size[::-1], interpolation=cv2.INTER_NEAREST)


def gaussian_blur(
    image: np.ndarray,
    sigma: float = 1.0,
    kernel_size: Optional[int] = None,
) -> np.ndarray:
    """Apply Gaussian blur to suppress acquisition artefacts."""
    if kernel_size is None:
        
        k = int(6 * sigma + 1)
        kernel_size = k if k % 2 == 1 else k + 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


def minmax_normalize(image: np.ndarray) -> np.ndarray:
    """Min-max normalisation to [0, 1]."""
    lo, hi = image.min(), image.max()
    if hi - lo < 1e-8:
        return np.zeros_like(image, dtype=np.float32)
    return ((image - lo) / (hi - lo)).astype(np.float32)


def standardize(image: np.ndarray, mean: float = MEAN, std: float = STD) -> np.ndarray:
    
    return ((image - mean) / (std + 1e-8)).astype(np.float32)


def preprocess_image(
    image: np.ndarray,
    size: Tuple[int, int] = (512, 512),
    blur_sigma: float = 1.0,
    mean: float = MEAN,
    std: float = STD,
) -> np.ndarray:

    img = resize(image.astype(np.float32), size)
    img = gaussian_blur(img, sigma=blur_sigma)
    img = minmax_normalize(img)
    img = standardize(img, mean, std)
    return img
