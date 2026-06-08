
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .augmentation import apply_transforms
from .preprocessing import (
    MEAN,
    STD,
    gaussian_blur,
    load_image,
    load_mask,
    minmax_normalize,
    preprocess_image,
    resize,
    resize_mask,
    standardize,
)


class MammographyDataset(Dataset):

    def __init__(
        self,
        data_root: str | Path,
        split: str,
        image_size: int = 512,
        transform: Optional[Callable] = None,
        blur_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.image_size = image_size
        self.transform = transform
        self.blur_sigma = blur_sigma

        labels_path = self.data_root / "labels.csv"
        if not labels_path.exists():
            raise FileNotFoundError(
                f"labels.csv not found at {labels_path}. "
                "Run the corresponding prepare_*.py script first."
            )
        df = pd.read_csv(labels_path)
        # Filter by split column if present, else use entire dataset
        if "split" in df.columns:
            df = df[df["split"] == split].reset_index(drop=True)
        self.samples: List[Dict] = df.to_dict("records")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_sample(self, record: Dict) -> Tuple[np.ndarray, np.ndarray, int]:
        img_path = self.data_root / "images" / record["filename"]
        mask_path = self.data_root / "masks" / record["filename"]
        label = int(record["label"])

        image = load_image(img_path)
        image = preprocess_image(image, (self.image_size, self.image_size), self.blur_sigma)

        if mask_path.exists():
            mask = load_mask(mask_path)
            mask = resize_mask(mask, (self.image_size, self.image_size))
        else:
            mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

        return image, mask, label

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        record = self.samples[idx]
        image, mask, label = self._load_sample(record)

        if self.transform is not None:
            # albumentations expects uint8 or float32; image is float32 ∈ ℝ
            result = apply_transforms(image, mask, self.transform)
            image = result["image"]
            mask = result["mask"]

        # Convert to tensors: (1, H, W) for image, (1, H, W) for mask
        image_tensor = torch.from_numpy(image).unsqueeze(0).float()
        mask_tensor = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
        label_tensor = torch.tensor([[label]], dtype=torch.float32)

        return {
            "image": image_tensor,     # (1, H, W)
            "mask": mask_tensor,       # (1, H, W) binary float
            "label": label_tensor,     # (1, 1) float
            "filename": record["filename"],
        }

    def get_class_weights(self) -> torch.Tensor:
        """Compute per-sample weights for WeightedRandomSampler."""
        labels = [int(s["label"]) for s in self.samples]
        class_counts = np.bincount(labels, minlength=2).astype(float)
        class_weights = 1.0 / (class_counts + 1e-8)
        sample_weights = torch.tensor(
            [class_weights[l] for l in labels], dtype=torch.float32
        )
        return sample_weights


class CBISDDSMDataset(MammographyDataset):

    pass


class INBreastDataset(MammographyDataset):

    pass
