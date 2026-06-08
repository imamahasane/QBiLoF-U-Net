
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SegmentationHead(nn.Module):

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logit = self.conv(x)                      # (B, 1, H, W)
        return torch.sigmoid(logit)


class ClassificationHead(nn.Module):

    def __init__(self, bottleneck_channels: int, dropout: float = 0.3) -> None:
        super().__init__()
        # Spatial attention from concatenated bottleneck + guided segmentation map
        self.attention_conv = nn.Sequential(
            nn.Conv2d(bottleneck_channels + 1, bottleneck_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(bottleneck_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(bottleneck_channels, 1, 1, bias=False),
            nn.Sigmoid(),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        hidden = bottleneck_channels // 2
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(bottleneck_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden, 1),
        )

    def forward(self, bottleneck: torch.Tensor, seg_map: torch.Tensor) -> torch.Tensor:
        m_down = F.interpolate(
            seg_map,
            size=bottleneck.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        attended_input = torch.cat([bottleneck, m_down], dim=1)
        attn = self.attention_conv(attended_input)          
        f_att = bottleneck * attn                          
        pooled = self.gap(f_att).flatten(1)               
        logit = self.classifier(pooled)                   
        return torch.sigmoid(logit)
