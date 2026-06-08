
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)

class SegmentationMetrics:

    def __init__(self, threshold: float = 0.5, eps: float = 1e-8) -> None:
        self.threshold = threshold
        self.eps = eps
        self._reset()

    def _reset(self) -> None:
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:

        pred_bin = (pred >= self.threshold).float()
        target = target.float()

        self.tp += (pred_bin * target).sum().item()
        self.fp += (pred_bin * (1 - target)).sum().item()
        self.fn += ((1 - pred_bin) * target).sum().item()
        self.tn += ((1 - pred_bin) * (1 - target)).sum().item()

    def compute(self) -> Dict[str, float]:
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        dice = (2 * tp + self.eps) / (2 * tp + fp + fn + self.eps)
        iou = (tp + self.eps) / (tp + fp + fn + self.eps)
        sensitivity = (tp + self.eps) / (tp + fn + self.eps)
        specificity = (tn + self.eps) / (tn + fp + self.eps)
        accuracy = (tp + tn + self.eps) / (tp + tn + fp + fn + self.eps)

        metrics = {
            "DSC": dice * 100,
            "IoU": iou * 100,
            "Sensitivity": sensitivity * 100,
            "Specificity": specificity * 100,
            "Accuracy": accuracy * 100,
        }
        self._reset()
        return metrics

class ClassificationMetrics:
    """Accumulates classification predictions and computes AUC, F1, Acc, etc."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self._probs: List[float] = []
        self._preds: List[int] = []
        self._targets: List[int] = []

    def _reset(self) -> None:
        self._probs = []
        self._preds = []
        self._targets = []

    def update(self, prob: torch.Tensor, target: torch.Tensor) -> None:

        prob_np = prob.detach().cpu().numpy().flatten()
        target_np = target.detach().cpu().numpy().flatten().astype(int)
        pred_np = (prob_np >= self.threshold).astype(int)

        self._probs.extend(prob_np.tolist())
        self._preds.extend(pred_np.tolist())
        self._targets.extend(target_np.tolist())

    def compute(self) -> Dict[str, float]:
        y_true = np.array(self._targets)
        y_pred = np.array(self._preds)
        y_prob = np.array(self._probs)

        acc = accuracy_score(y_true, y_pred) * 100
        f1 = f1_score(y_true, y_pred, zero_division=0) * 100

        tp = ((y_pred == 1) & (y_true == 1)).sum()
        tn = ((y_pred == 0) & (y_true == 0)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        sensitivity = (tp / (tp + fn + 1e-8)) * 100
        specificity = (tn / (tn + fp + 1e-8)) * 100

        try:
            auc = roc_auc_score(y_true, y_prob) * 100
        except ValueError:
            auc = 0.0

        metrics = {
            "Accuracy": acc,
            "F1": f1,
            "Sensitivity": sensitivity,
            "Specificity": specificity,
            "AUC": auc,
        }
        self._reset()
        return metrics

def compute_all_metrics(
    seg_preds: List[torch.Tensor],
    seg_targets: List[torch.Tensor],
    cls_probs: List[torch.Tensor],
    cls_targets: List[torch.Tensor],
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:

    seg_m = SegmentationMetrics(threshold)
    cls_m = ClassificationMetrics(threshold)

    for sp, st in zip(seg_preds, seg_targets):
        seg_m.update(sp, st)
    for cp, ct in zip(cls_probs, cls_targets):
        cls_m.update(cp, ct)

    return {
        "segmentation": seg_m.compute(),
        "classification": cls_m.compute(),
    }
