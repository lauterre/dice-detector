from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .utils import cxcywh_to_xyxy, giou_loss


class YoloLikeLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        image_size: int,
        bbox_weight: float = 5.0,
        obj_weight: float = 1.0,
        cls_weight: float = 1.0,
        cls_label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.image_size = image_size
        self.bbox_weight = bbox_weight
        self.obj_weight = obj_weight
        self.cls_weight = cls_weight
        self.cls_label_smoothing = cls_label_smoothing

    def forward(self, outputs: list[torch.Tensor], targets: list[dict]) -> tuple[torch.Tensor, dict[str, float]]:
        device = outputs[0].device
        total_obj = torch.tensor(0.0, device=device)
        total_cls = torch.tensor(0.0, device=device)
        total_box = torch.tensor(0.0, device=device)
        positives = 0

        for out in outputs:
            b, h, w, _ = out.shape
            obj_target = torch.zeros((b, h, w), device=device)
            cls_targets: list[torch.Tensor] = []
            cls_preds: list[torch.Tensor] = []
            pred_boxes: list[torch.Tensor] = []
            target_boxes: list[torch.Tensor] = []

            for i, target in enumerate(targets):
                box_px = target["boxes"][0].to(device)
                box = box_px / float(self.image_size)
                cx = ((box[0] + box[2]) / 2).clamp(0, 0.999)
                cy = ((box[1] + box[3]) / 2).clamp(0, 0.999)
                gx = int((cx * w).item())
                gy = int((cy * h).item())
                obj_target[i, gy, gx] = 1.0

                raw = out[i, gy, gx]
                pred_xy = (raw[0:2].sigmoid() + torch.tensor([gx, gy], device=device)) / torch.tensor([w, h], device=device)
                pred_wh = raw[2:4].sigmoid()
                pred_box = cxcywh_to_xyxy(torch.cat((pred_xy, pred_wh)).unsqueeze(0)).squeeze(0).clamp(0, 1)
                pred_boxes.append(pred_box)
                target_boxes.append(box)
                cls_preds.append(raw[5:].unsqueeze(0))
                cls_targets.append(target["labels"][0].to(device).view(1))
                positives += 1

            total_obj = total_obj + F.binary_cross_entropy_with_logits(out[..., 4], obj_target)
            if pred_boxes:
                pred_box_tensor = torch.stack(pred_boxes)
                target_box_tensor = torch.stack(target_boxes)
                total_box = total_box + giou_loss(pred_box_tensor, target_box_tensor).mean()
                total_cls = total_cls + F.cross_entropy(
                    torch.cat(cls_preds),
                    torch.cat(cls_targets),
                    label_smoothing=self.cls_label_smoothing,
                )

        n_scales = max(len(outputs), 1)
        loss = (
            self.obj_weight * total_obj / n_scales
            + self.bbox_weight * total_box / n_scales
            + self.cls_weight * total_cls / n_scales
        )
        logs = {
            "loss": float(loss.detach().cpu()),
            "obj_loss": float((total_obj / n_scales).detach().cpu()),
            "bbox_loss": float((total_box / n_scales).detach().cpu()),
            "cls_loss": float((total_cls / n_scales).detach().cpu()),
            "positives": float(positives),
        }
        return loss, logs
