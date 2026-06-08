
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch


def _tensor_to_numpy_image(tensor: torch.Tensor) -> np.ndarray:
    img = tensor.squeeze().cpu().numpy()
    img = (img * 0.229 + 0.485).clip(0, 1)
    return img


def visualize_predictions(
    image: torch.Tensor,
    seg_map: torch.Tensor,
    seg_mask: torch.Tensor,
    cls_prob: float,
    cls_label: int,
    gt_mask: Optional[torch.Tensor] = None,
    gt_label: Optional[int] = None,
    save_path: Optional[str | Path] = None,
    title: str = "",
) -> None:

    n_cols = 4 if gt_mask is not None else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))

    img_np = _tensor_to_numpy_image(image)
    axes[0].imshow(img_np, cmap="gray")
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(seg_map.squeeze().cpu().numpy(), cmap="hot", vmin=0, vmax=1)
    axes[1].set_title("Seg Probability")
    axes[1].axis("off")

    axes[2].imshow(img_np, cmap="gray")
    mask_np = seg_mask.squeeze().cpu().numpy()
    axes[2].imshow(mask_np, cmap="Reds", alpha=0.4)
    cls_text = f"{'Malignant' if cls_label else 'Benign'} ({cls_prob:.2f})"
    axes[2].set_title(f"Prediction: {cls_text}")
    axes[2].axis("off")

    if gt_mask is not None:
        axes[3].imshow(img_np, cmap="gray")
        axes[3].imshow(gt_mask.squeeze().cpu().numpy(), cmap="Greens", alpha=0.4)
        gt_text = f"{'Malignant' if gt_label else 'Benign'}" if gt_label is not None else "GT"
        axes[3].set_title(f"Ground Truth: {gt_text}")
        axes[3].axis("off")

    if title:
        fig.suptitle(title, fontsize=12)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def visualize_batch(
    images: torch.Tensor,
    seg_maps: torch.Tensor,
    gt_masks: torch.Tensor,
    n_samples: int = 4,
    save_path: Optional[str | Path] = None,
) -> None:
    """Grid visualisation for a batch of samples."""
    n = min(n_samples, images.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i in range(n):
        img = _tensor_to_numpy_image(images[i])
        axes[i, 0].imshow(img, cmap="gray")
        axes[i, 0].set_title("Input")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(seg_maps[i].squeeze().cpu().numpy(), cmap="hot")
        axes[i, 1].set_title("Predicted")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(gt_masks[i].squeeze().cpu().numpy(), cmap="gray")
        axes[i, 2].set_title("GT Mask")
        axes[i, 2].axis("off")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
