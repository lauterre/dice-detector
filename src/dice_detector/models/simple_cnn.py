from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SmallBackbone(nn.Module):
    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        c = base_channels
        self.features = nn.Sequential(
            ConvBNAct(3, c, stride=2),
            ConvBNAct(c, c, stride=1),
            ConvBNAct(c, c * 2, stride=2),
            ConvBNAct(c * 2, c * 2, stride=1),
            ConvBNAct(c * 2, c * 4, stride=2),
            ConvBNAct(c * 4, c * 4, stride=1),
            ConvBNAct(c * 4, c * 8, stride=2),
            ConvBNAct(c * 8, c * 8, stride=1),
            ConvBNAct(c * 8, c * 12, stride=2),
        )
        self.out_channels = c * 12

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class DiceBoxTypeNet(nn.Module):
    """Single-object detector that predicts bbox plus die type."""

    def __init__(self, num_types: int, base_channels: int = 32) -> None:
        super().__init__()
        self.backbone = SmallBackbone(base_channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        hidden = self.backbone.out_channels
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(inplace=True),
        )
        self.bbox_head = nn.Linear(hidden // 2, 4)
        self.type_head = nn.Linear(hidden // 2, num_types)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.pool(self.backbone(x))
        hidden = self.head(feat)
        return {
            "bbox": self.bbox_head(hidden).sigmoid(),
            "type_logits": self.type_head(hidden),
        }


class DiceCropClassifier(nn.Module):
    def __init__(self, num_classes: int, base_channels: int = 32) -> None:
        super().__init__()
        self.backbone = SmallBackbone(base_channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.20),
            nn.Linear(self.backbone.out_channels, self.backbone.out_channels // 2),
            nn.SiLU(inplace=True),
            nn.Linear(self.backbone.out_channels // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.backbone(x)))


def bbox_l1_giou_loss(pred_cxcywh: torch.Tensor, target_cxcywh: torch.Tensor) -> torch.Tensor:
    from dice_detector.utils import cxcywh_to_xyxy, giou_loss

    pred_xyxy = cxcywh_to_xyxy(pred_cxcywh).clamp(0, 1)
    target_xyxy = cxcywh_to_xyxy(target_cxcywh).clamp(0, 1)
    return F.l1_loss(pred_cxcywh, target_cxcywh) + giou_loss(pred_xyxy, target_xyxy).mean()
