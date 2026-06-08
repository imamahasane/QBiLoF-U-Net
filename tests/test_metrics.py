"""Unit tests for evaluation metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evaluation.metrics import ClassificationMetrics, SegmentationMetrics


def test_seg_metrics_perfect():
    m = SegmentationMetrics()
    pred = torch.ones(2, 1, 32, 32)
    target = torch.ones(2, 1, 32, 32)
    m.update(pred, target)
    result = m.compute()
    assert result["DSC"] > 99.0
    assert result["Sensitivity"] > 99.0


def test_seg_metrics_all_wrong():
    m = SegmentationMetrics()
    pred = torch.ones(2, 1, 32, 32)
    target = torch.zeros(2, 1, 32, 32)
    m.update(pred, target)
    result = m.compute()
    assert result["DSC"] < 1.0
    assert result["Specificity"] < 1.0


def test_cls_metrics_all_correct():
    m = ClassificationMetrics()
    prob = torch.ones(4, 1)         # all classified as malignant
    target = torch.ones(4, 1)       # all ground-truth malignant
    m.update(prob, target)
    result = m.compute()
    assert result["Accuracy"] > 99.0
    assert result["F1"] > 99.0


def test_cls_metrics_accumulation():
    m = ClassificationMetrics()
    for _ in range(3):
        prob = torch.tensor([[0.9], [0.1], [0.8], [0.2]])
        target = torch.tensor([[1], [0], [1], [0]])
        m.update(prob, target)
    result = m.compute()
    assert result["Accuracy"] > 99.0
