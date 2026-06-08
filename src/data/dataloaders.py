
from __future__ import annotations

from typing import Dict, Tuple

import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, WeightedRandomSampler

from .augmentation import build_train_transforms, build_val_transforms
from .datasets import CBISDDSMDataset, INBreastDataset, MammographyDataset


_DATASET_MAP = {
    "cbis_ddsm": CBISDDSMDataset,
    "inbreast": INBreastDataset,
}


def _build_dataset(cfg: DictConfig, split: str) -> MammographyDataset:
    dataset_name = cfg.dataset.name.lower()
    if dataset_name not in _DATASET_MAP:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Choose from {list(_DATASET_MAP)}")

    transform = (
        build_train_transforms(
            image_size=cfg.data.image_size,
            horizontal_flip_p=cfg.augmentation.horizontal_flip_p,
            vertical_flip_p=cfg.augmentation.vertical_flip_p,
            rotate_limit=cfg.augmentation.rotate_limit,
            rotate_p=cfg.augmentation.rotate_p,
            brightness_contrast_p=cfg.augmentation.brightness_contrast_p,
            gaussian_blur_p=cfg.augmentation.gaussian_blur_p,
            gaussian_blur_sigma=tuple(cfg.augmentation.gaussian_blur_sigma),
            elastic_transform_p=cfg.augmentation.elastic_transform_p,
            grid_distortion_p=cfg.augmentation.grid_distortion_p,
        )
        if split == "train"
        else build_val_transforms()
    )

    return _DATASET_MAP[dataset_name](
        data_root=cfg.paths.data_root,
        split=split,
        image_size=cfg.data.image_size,
        transform=transform,
    )


def build_dataloaders(
    cfg: DictConfig,
) -> Tuple[DataLoader, DataLoader, DataLoader]:

    train_ds = _build_dataset(cfg, "train")
    val_ds = _build_dataset(cfg, "val")
    test_ds = _build_dataset(cfg, "test")

    if cfg.dataset.get("use_weighted_sampler", True):
        weights = train_ds.get_class_weights()
        sampler = WeightedRandomSampler(
            weights, num_samples=len(weights), replacement=True
        )
        shuffle = False
    else:
        sampler = None
        shuffle = True

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )
    return train_loader, val_loader, test_loader
