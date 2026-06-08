"""Unit tests for multi-task loss functions."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from losses.multitask_loss import BCEDiceLoss, DiceLoss, MultiTaskLoss


def test_dice_loss_perfect_prediction():
    loss = DiceLoss()
    pred = torch.ones(2, 1, 32, 32)
    target = torch.ones(2, 1, 32, 32)
    val = loss(pred, target)
    assert val.item() < 0.01, "Perfect prediction should yield ~0 Dice loss"


def test_dice_loss_worst_prediction():
    loss = DiceLoss()
    pred = torch.ones(2, 1, 32, 32)
    target = torch.zeros(2, 1, 32, 32)
    val = loss(pred, target)
    assert val.item() > 0.9, "Worst prediction should yield ~1 Dice loss"


def test_bce_dice_loss_range():
    loss = BCEDiceLoss(bce_weight=0.5)
    pred = torch.sigmoid(torch.randn(2, 1, 32, 32))
    target = torch.randint(0, 2, (2, 1, 32, 32)).float()
    val = loss(pred, target)
    assert 0.0 <= val.item() <= 10.0


def test_multitask_loss_keys():
    criterion = MultiTaskLoss()
    seg_pred = torch.sigmoid(torch.randn(2, 1, 32, 32))
    seg_target = torch.randint(0, 2, (2, 1, 32, 32)).float()
    cls_pred = torch.sigmoid(torch.randn(2, 1))
    cls_target = torch.randint(0, 2, (2, 1)).float()
    losses = criterion(seg_pred, seg_target, cls_pred, cls_target)
    assert "total" in losses and "seg" in losses and "cls" in losses


def test_multitask_loss_weights():
    """Verify that loss weights scale the total correctly."""
    criterion = MultiTaskLoss(seg_loss_weight=1.0, cls_loss_weight=0.0)
    seg_pred = torch.sigmoid(torch.randn(2, 1, 16, 16))
    seg_target = torch.randint(0, 2, (2, 1, 16, 16)).float()
    cls_pred = torch.sigmoid(torch.randn(2, 1))
    cls_target = torch.randint(0, 2, (2, 1)).float()
    losses = criterion(seg_pred, seg_target, cls_pred, cls_target)
    assert abs(losses["total"].item() - losses["seg"].item()) < 1e-5
