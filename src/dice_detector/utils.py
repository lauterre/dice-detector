from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but this Python environment cannot use CUDA. "
            f"torch={torch.__version__}, torch.version.cuda={torch.version.cuda}. "
            "Install a CUDA-enabled PyTorch build or run with device: cpu."
        )
    return torch.device(name)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_path(path: str | Path) -> str:
    return os.fspath(path).replace("\\", "/")


def xyxy_to_cxcywh(box: list[float] | tuple[float, float, float, float]) -> list[float]:
    x1, y1, x2, y2 = box
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]


def cxcywh_to_xyxy(box: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = box.unbind(-1)
    return torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), dim=-1)


def box_iou_xyxy(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area1 = ((boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) *
             (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0))
    area2 = ((boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) *
             (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0))
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-7)


def giou_loss(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor) -> torch.Tensor:
    x1 = torch.maximum(pred_xyxy[:, 0], target_xyxy[:, 0])
    y1 = torch.maximum(pred_xyxy[:, 1], target_xyxy[:, 1])
    x2 = torch.minimum(pred_xyxy[:, 2], target_xyxy[:, 2])
    y2 = torch.minimum(pred_xyxy[:, 3], target_xyxy[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

    area_p = ((pred_xyxy[:, 2] - pred_xyxy[:, 0]).clamp(min=0) *
              (pred_xyxy[:, 3] - pred_xyxy[:, 1]).clamp(min=0))
    area_t = ((target_xyxy[:, 2] - target_xyxy[:, 0]).clamp(min=0) *
              (target_xyxy[:, 3] - target_xyxy[:, 1]).clamp(min=0))
    union = area_p + area_t - inter
    iou = inter / union.clamp(min=1e-7)

    cx1 = torch.minimum(pred_xyxy[:, 0], target_xyxy[:, 0])
    cy1 = torch.minimum(pred_xyxy[:, 1], target_xyxy[:, 1])
    cx2 = torch.maximum(pred_xyxy[:, 2], target_xyxy[:, 2])
    cy2 = torch.maximum(pred_xyxy[:, 3], target_xyxy[:, 3])
    convex = (cx2 - cx1).clamp(min=0) * (cy2 - cy1).clamp(min=0)
    giou = iou - (convex - union) / convex.clamp(min=1e-7)
    return 1.0 - giou
