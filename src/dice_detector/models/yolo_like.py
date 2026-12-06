from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel: int = 3, stride: int = 1) -> None:
        super().__init__()
        padding = kernel // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(8, channels // 2)
        self.block = nn.Sequential(
            ConvBNAct(channels, hidden, kernel=1),
            ConvBNAct(hidden, channels, kernel=3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class CSPStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, blocks: int) -> None:
        super().__init__()
        layers: list[nn.Module] = [ConvBNAct(in_channels, out_channels, stride=2)]
        layers.extend(ResidualBlock(out_channels) for _ in range(blocks))
        self.stage = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage(x)


class DetectHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [ConvBNAct(in_channels, in_channels)]
        if dropout > 0:
            layers.append(nn.Dropout2d(p=dropout))
        layers.append(nn.Conv2d(in_channels, 5 + num_classes, kernel_size=1))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x).permute(0, 2, 3, 1).contiguous()


class YoloLikeDetector(nn.Module):
    def __init__(self, num_classes: int, base_channels: int = 32, num_scales: int = 3, dropout: float = 0.0) -> None:
        super().__init__()
        if num_scales not in {1, 2, 3}:
            raise ValueError("num_scales must be 1, 2, or 3")
        c = base_channels
        self.num_scales = num_scales
        self.stem = nn.Sequential(ConvBNAct(3, c), ConvBNAct(c, c, stride=2))
        self.stage2 = CSPStage(c, c * 2, blocks=1)
        self.stage3 = CSPStage(c * 2, c * 4, blocks=2)
        self.stage4 = CSPStage(c * 4, c * 8, blocks=2)
        self.stage5 = CSPStage(c * 8, c * 16, blocks=1)
        self.lat5 = ConvBNAct(c * 16, c * 8, kernel=1)
        self.lat4 = ConvBNAct(c * 8, c * 8, kernel=1)
        self.lat3 = ConvBNAct(c * 4, c * 4, kernel=1)
        self.fuse4 = ConvBNAct(c * 16, c * 8)
        self.fuse3 = ConvBNAct(c * 12, c * 4)
        self.down3 = ConvBNAct(c * 4, c * 8, stride=2)
        self.pan4 = ConvBNAct(c * 16, c * 8)
        self.down4 = ConvBNAct(c * 8, c * 8, stride=2)
        self.pan5 = ConvBNAct(c * 16, c * 8)
        self.head3 = DetectHead(c * 4, num_classes, dropout=dropout)
        self.head4 = DetectHead(c * 8, num_classes, dropout=dropout)
        self.head5 = DetectHead(c * 8, num_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        _p2 = self.stage2(x)
        p3 = self.stage3(_p2)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        n5 = self.lat5(p5)
        n4 = self.fuse4(torch.cat([F.interpolate(n5, size=p4.shape[-2:], mode="nearest"), self.lat4(p4)], dim=1))
        n3 = self.fuse3(torch.cat([F.interpolate(n4, size=p3.shape[-2:], mode="nearest"), self.lat3(p3)], dim=1))
        p4_out = self.pan4(torch.cat([self.down3(n3), n4], dim=1))
        p5_out = self.pan5(torch.cat([self.down4(p4_out), n5], dim=1))
        outputs = [self.head3(n3), self.head4(p4_out), self.head5(p5_out)]
        return outputs[: self.num_scales]


def decode_output(out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, h, w, c = out.shape
    device = out.device
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    xy = (out[..., 0:2].sigmoid() + torch.stack([xx, yy], dim=-1)) / torch.tensor([w, h], device=device)
    wh = out[..., 2:4].sigmoid()
    half = wh / 2
    boxes = torch.cat([xy - half, xy + half], dim=-1).clamp(0, 1)
    obj = out[..., 4].sigmoid()
    cls_prob = out[..., 5:].softmax(dim=-1)
    cls_score, labels = cls_prob.max(dim=-1)
    scores = obj * cls_score
    return boxes.view(b, -1, 4), scores.view(b, -1), labels.view(b, -1)


def predict_single(outputs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    boxes_all: list[torch.Tensor] = []
    scores_all: list[torch.Tensor] = []
    labels_all: list[torch.Tensor] = []
    for out in outputs:
        boxes, scores, labels = decode_output(out)
        boxes_all.append(boxes[0])
        scores_all.append(scores[0])
        labels_all.append(labels[0])
    boxes = torch.cat(boxes_all, dim=0)
    scores = torch.cat(scores_all, dim=0)
    labels = torch.cat(labels_all, dim=0)
    best = int(scores.argmax().item())
    return boxes[best:best + 1], scores[best:best + 1], labels[best:best + 1]
