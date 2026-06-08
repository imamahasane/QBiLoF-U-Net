
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:

        pred = pred.contiguous().view(pred.size(0), -1)
        target = target.contiguous().view(target.size(0), -1)
        intersection = (pred * target).sum(dim=1)
        dice = (2.0 * intersection + self.eps) / (pred.sum(dim=1) + target.sum(dim=1) + self.eps)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):


    def __init__(self, bce_weight: float = 0.5, eps: float = 1e-6) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice = DiceLoss(eps)
        self.bce = nn.BCELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:

        target = target.float()
        l_bce = self.bce(pred, target)
        l_dice = self.dice(pred, target)
        return self.bce_weight * l_bce + (1.0 - self.bce_weight) * l_dice


class MultiTaskLoss(nn.Module):


    def __init__(
        self,
        seg_loss_weight: float = 1.0,
        cls_loss_weight: float = 0.5,
        bce_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.seg_loss_weight = seg_loss_weight
        self.cls_loss_weight = cls_loss_weight
        self.seg_loss = BCEDiceLoss(bce_weight)
        self.cls_loss = nn.BCELoss()

    def forward(
        self,
        seg_pred: torch.Tensor,
        seg_target: torch.Tensor,
        cls_pred: torch.Tensor,
        cls_target: torch.Tensor,
    ) -> dict[str, torch.Tensor]:

        seg_target = seg_target.float()
        cls_target = cls_target.float()

        l_seg = self.seg_loss(seg_pred, seg_target)
        l_cls = self.cls_loss(cls_pred, cls_target)
        total = self.seg_loss_weight * l_seg + self.cls_loss_weight * l_cls

        return {"total": total, "seg": l_seg, "cls": l_cls}
