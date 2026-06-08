
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

def _conv_bn_relu(
    in_ch: int,
    out_ch: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    groups: int = 1,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, groups=groups, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )

class FireBlock(nn.Module):

    def __init__(self, in_channels: int, squeeze_ratio: float = 0.25) -> None:
        super().__init__()
        squeeze_channels = max(1, int(in_channels * squeeze_ratio))
        expand_1x1 = in_channels // 2
        expand_3x3 = in_channels - expand_1x1

        self.squeeze = nn.Sequential(
            nn.Conv2d(in_channels, squeeze_channels, 1, bias=False),
            nn.BatchNorm2d(squeeze_channels),
            nn.ReLU(inplace=True),
        )
        self.expand_1x1 = nn.Sequential(
            nn.Conv2d(squeeze_channels, expand_1x1, 1, bias=False),
            nn.BatchNorm2d(expand_1x1),
            nn.ReLU(inplace=True),
        )
        self.expand_3x3 = nn.Sequential(
            nn.Conv2d(squeeze_channels, expand_3x3, 3, padding=1, bias=False),
            nn.BatchNorm2d(expand_3x3),
            nn.ReLU(inplace=True),
        )
        
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.squeeze(x)
        e = torch.cat([self.expand_1x1(s), self.expand_3x3(s)], dim=1)
        return self.relu(self.proj(e) + x)

class GFEMLite(nn.Module):
    """Channel attention via global average pooling + two-layer MLP bottleneck.
    Adaptively recalibrates channel-wise feature responses to capture long-range
    contextual dependencies."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        bottleneck = max(1, channels // reduction)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, bottleneck, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(bottleneck, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        g = self.gap(x).view(b, c)           # (B, C)
        a = self.fc(g).view(b, c, 1, 1)      # (B, C, 1, 1)
        return x * a                          # channel-wise multiplication

class LFEMLite(nn.Module):

    def __init__(self, channels: int) -> None:
        super().__init__()
        
        self.dw_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        
        self.pw_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pw_conv(self.dw_conv(x))
        return self.relu(out + x)

class LocationAwareGate(nn.Module):
    """Spatial attention gate that adaptively suppresses irrelevant background
    while amplifying discriminative lesion regions."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_conv(x)    # (B, 1, H, W) spatial mask
        return x * gate

class BiLoFDown(nn.Module):


    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        squeeze_ratio: float = 0.25,
        gfem_reduction: int = 4,
    ) -> None:
        super().__init__()
        
        self.proj = (
            _conv_bn_relu(in_channels, out_channels, kernel_size=1, padding=0)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.fire = FireBlock(out_channels, squeeze_ratio)
        self.gfem = GFEMLite(out_channels, gfem_reduction)
        self.lfem = LFEMLite(out_channels)
        
        self.fusion_bn = nn.BatchNorm2d(out_channels)
        self.fusion_relu = nn.ReLU(inplace=True)
        self.gate = LocationAwareGate(out_channels)
        
        self.downsample = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.proj(x)
        e = self.fire(x)                              # Fire-based extraction
        g = self.gfem(e)                              # Global channel attention
        l = self.lfem(e)                              # Local boundary features
        fused = self.fusion_relu(self.fusion_bn(g + l))  # Bi-context fusion
        skip = self.gate(fused)                       # Location-aware gating
        down = self.downsample(skip)                  # Stride-2 spatial reduction
        return skip, down

class SkipConnectionGate(nn.Module):

    def __init__(self, decoder_ch: int, skip_ch: int) -> None:
        super().__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(decoder_ch, skip_ch, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, d_up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        gate = self.gate_conv(d_up)   # (B, skip_ch, H, W)
        return gate * skip

class BiLoFUp(nn.Module):
    """Bi-Context Location-Aware Upsampling decoder block."""

    def __init__(
        self,
        in_channels: int,     
        skip_channels: int,   
        out_channels: int,
        squeeze_ratio: float = 0.25,
        gfem_reduction: int = 4,
    ) -> None:
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.skip_gate = SkipConnectionGate(in_channels, skip_channels)
        concat_ch = in_channels + skip_channels
        self.proj = _conv_bn_relu(concat_ch, out_channels, kernel_size=1, padding=0)
        # φ: global + local + Fire refinement
        self.fire = FireBlock(out_channels, squeeze_ratio)
        self.gfem = GFEMLite(out_channels, gfem_reduction)
        self.lfem = LFEMLite(out_channels)
        self.fusion_bn = nn.BatchNorm2d(out_channels)
        self.fusion_relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        d_up = self.upsample(x)
        
        if d_up.shape[-2:] != skip.shape[-2:]:
            d_up = F.interpolate(d_up, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        s_hat = self.skip_gate(d_up, skip)           # Gated skip
        cat = torch.cat([d_up, s_hat], dim=1)        # Concat
        out = self.proj(cat)
        e = self.fire(out)
        g = self.gfem(e)
        l = self.lfem(e)
        return self.fusion_relu(self.fusion_bn(g + l))
