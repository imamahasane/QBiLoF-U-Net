
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from .blocks import BiLoFDown, BiLoFUp, FireBlock, GFEMLite, LFEMLite
from .heads import ClassificationHead, SegmentationHead


class Bottleneck(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        squeeze_ratio: float = 0.25,
        gfem_reduction: int = 4,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.fire = FireBlock(out_channels, squeeze_ratio)
        self.gfem = GFEMLite(out_channels, gfem_reduction)
        self.lfem = LFEMLite(out_channels)
        self.fusion_bn = nn.BatchNorm2d(out_channels)
        self.fusion_relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        e = self.fire(x)
        g = self.gfem(e)
        l = self.lfem(e)
        return self.fusion_relu(self.fusion_bn(g + l))


class BiLoGNet(nn.Module):

    def __init__(
        self,
        in_channels: int = 1,
        encoder_channels: List[int] = None,
        bottleneck_channels: int = 512,
        squeeze_ratio: float = 0.25,
        gfem_reduction: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if encoder_channels is None:
            encoder_channels = [32, 64, 128, 256]

        self.encoder_channels = encoder_channels
        self.bottleneck_channels = bottleneck_channels

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, encoder_channels[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(encoder_channels[0]),
            nn.ReLU(inplace=True),
        )

        self.encoder = nn.ModuleList()
        in_ch = encoder_channels[0]
        for out_ch in encoder_channels:
            self.encoder.append(
                BiLoFDown(in_ch, out_ch, squeeze_ratio, gfem_reduction)
            )
            in_ch = out_ch

        self.bottleneck = Bottleneck(
            encoder_channels[-1], bottleneck_channels, squeeze_ratio, gfem_reduction
        )

        decoder_skip_channels = list(reversed(encoder_channels))   # [256,128,64,32]
        decoder_out_channels = list(reversed(encoder_channels))    # [256,128,64,32]
        # Each decoder stage receives output of the previous stage as input
        decoder_in_channels = [bottleneck_channels] + decoder_out_channels[:-1]  # [512,256,128,64]

        self.decoder = nn.ModuleList()
        for in_ch, skip_ch, out_ch in zip(
            decoder_in_channels, decoder_skip_channels, decoder_out_channels
        ):
            self.decoder.append(
                BiLoFUp(in_ch, skip_ch, out_ch, squeeze_ratio, gfem_reduction)
            )

        self.seg_head = SegmentationHead(encoder_channels[0])
        self.cls_head = ClassificationHead(bottleneck_channels, dropout)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Stem
        x = self.stem(x)

        skips: List[torch.Tensor] = []
        for enc_block in self.encoder:
            skip, x = enc_block(x)
            skips.append(skip)

        bottleneck_feat = self.bottleneck(x)

        d = bottleneck_feat
        for i, dec_block in enumerate(self.decoder):
            skip = skips[-(i + 1)]   # reverse order
            d = dec_block(d, skip)

        seg_map = self.seg_head(d)

        cls_prob = self.cls_head(bottleneck_feat, seg_map)

        return {"seg_map": seg_map, "cls_prob": cls_prob}

    def predict(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            out = self.forward(x)
        out["seg_mask"] = (out["seg_map"] >= 0.5).float()
        out["cls_label"] = (out["cls_prob"] >= 0.5).long()
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
