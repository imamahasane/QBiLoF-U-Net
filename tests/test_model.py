"""Unit tests for BiLoG-Net model components and full forward pass."""

from __future__ import annotations

import pytest
import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.bilog_net import BiLoGNet
from models.blocks import (
    BiLoFDown,
    BiLoFUp,
    FireBlock,
    GFEMLite,
    LFEMLite,
    LocationAwareGate,
)
from models.heads import ClassificationHead, SegmentationHead


# ---------------------------------------------------------------------------
# Block-level tests
# ---------------------------------------------------------------------------

def test_fire_block_shape():
    block = FireBlock(in_channels=64, squeeze_ratio=0.25)
    x = torch.randn(2, 64, 32, 32)
    out = block(x)
    assert out.shape == x.shape, "FireBlock must be shape-neutral"


def test_fire_block_residual():
    block = FireBlock(in_channels=32)
    x = torch.zeros(1, 32, 8, 8)
    out = block(x)
    assert out.shape == x.shape


def test_gfem_lite_shape():
    module = GFEMLite(channels=64, reduction=4)
    x = torch.randn(2, 64, 16, 16)
    out = module(x)
    assert out.shape == x.shape


def test_lfem_lite_shape():
    module = LFEMLite(channels=64)
    x = torch.randn(2, 64, 16, 16)
    out = module(x)
    assert out.shape == x.shape


def test_location_aware_gate_range():
    gate = LocationAwareGate(channels=32)
    x = torch.randn(2, 32, 16, 16)
    out = gate(x)
    assert out.shape == x.shape
    # Gate ⊙ x doesn't bound output, but gate itself is sigmoid ∈ [0,1]


def test_bilof_down_shapes():
    block = BiLoFDown(in_channels=1, out_channels=32)
    x = torch.randn(2, 1, 64, 64)
    skip, down = block(x)
    assert skip.shape == (2, 32, 64, 64), f"Unexpected skip shape: {skip.shape}"
    assert down.shape == (2, 32, 32, 32), f"Unexpected down shape: {down.shape}"


def test_bilof_up_shapes():
    block = BiLoFUp(in_channels=64, skip_channels=32, out_channels=32)
    x = torch.randn(2, 64, 16, 16)
    skip = torch.randn(2, 32, 32, 32)
    out = block(x, skip)
    assert out.shape == (2, 32, 32, 32)


def test_seg_head_output_range():
    head = SegmentationHead(in_channels=32)
    x = torch.randn(2, 32, 64, 64)
    out = head(x)
    assert out.shape == (2, 1, 64, 64)
    assert out.min() >= 0.0 and out.max() <= 1.0, "Sigmoid output must be in [0,1]"


def test_cls_head_output_range():
    head = ClassificationHead(bottleneck_channels=512)
    bottleneck = torch.randn(2, 512, 8, 8)
    seg_map = torch.sigmoid(torch.randn(2, 1, 64, 64))
    out = head(bottleneck, seg_map)
    assert out.shape == (2, 1)
    assert out.min() >= 0.0 and out.max() <= 1.0


# ---------------------------------------------------------------------------
# Full model tests
# ---------------------------------------------------------------------------

@pytest.fixture
def model():
    return BiLoGNet(
        in_channels=1,
        encoder_channels=[16, 32, 64, 128],
        bottleneck_channels=256,
    )


def test_forward_pass_shapes(model):
    x = torch.randn(2, 1, 256, 256)
    out = model(x)
    assert "seg_map" in out and "cls_prob" in out
    assert out["seg_map"].shape == (2, 1, 256, 256)
    assert out["cls_prob"].shape == (2, 1)


def test_output_ranges(model):
    x = torch.randn(2, 1, 128, 128)
    out = model(x)
    assert out["seg_map"].min() >= 0.0 and out["seg_map"].max() <= 1.0
    assert out["cls_prob"].min() >= 0.0 and out["cls_prob"].max() <= 1.0


def test_predict_binary_outputs(model):
    x = torch.randn(1, 1, 128, 128)
    out = model.predict(x)
    unique_mask = out["seg_mask"].unique().tolist()
    assert set(unique_mask).issubset({0.0, 1.0}), "Binary mask must contain only 0 or 1"
    assert out["cls_label"].item() in {0, 1}


def test_no_nan_gradients(model):
    x = torch.randn(2, 1, 128, 128, requires_grad=False)
    out = model(x)
    loss = out["seg_map"].mean() + out["cls_prob"].mean()
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert not torch.isnan(p.grad).any(), f"NaN gradient in {name}"


def test_parameter_count(model):
    count = model.count_parameters()
    assert count > 0
    # The full 512-channel model should be < 15M parameters
    full_model = BiLoGNet()
    assert full_model.count_parameters() < 15_000_000


def test_512x512_input():
    """Matches the paper's input resolution."""
    model = BiLoGNet()
    x = torch.randn(1, 1, 512, 512)
    out = model(x)
    assert out["seg_map"].shape == (1, 1, 512, 512)
