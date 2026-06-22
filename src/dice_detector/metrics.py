from __future__ import annotations

import torch

from .utils import box_iou_xyxy


class DetectionStats:
    def __init__(self) -> None:
        self.ious: list[float] = []
        self.correct_class = 0
        self.correct_type = 0
        self.correct_face = 0
        self.total = 0

    def update(
        self,
        pred_box: torch.Tensor,
        pred_label: int,
        true_box: torch.Tensor,
        true_label: int,
        class_names: list[str],
    ) -> None:
        iou = float(box_iou_xyxy(pred_box.view(1, 4), true_box.view(1, 4))[0, 0].cpu())
        self.ious.append(iou)
        self.total += 1
        matched = iou >= 0.5
        if matched and pred_label == true_label:
            self.correct_class += 1
        pred_name = class_names[pred_label]
        true_name = class_names[true_label]
        pred_type, pred_face = pred_name.split("_", 1)
        true_type, true_face = true_name.split("_", 1)
        if matched and pred_type == true_type:
            self.correct_type += 1
        if matched and pred_face == true_face:
            self.correct_face += 1

    def summary(self) -> dict[str, float]:
        if self.total == 0:
            return {"mean_iou": 0.0, "ap50_proxy": 0.0, "class_accuracy": 0.0}
        ious = torch.tensor(self.ious)
        thresholds = torch.arange(0.50, 1.00, 0.05)
        map_proxy = torch.stack([(ious >= t).float().mean() for t in thresholds]).mean()
        return {
            "mean_iou": float(ious.mean()),
            "ap50_proxy": float((ious >= 0.5).float().mean()),
            "map50_95_proxy": float(map_proxy),
            "class_accuracy": self.correct_class / self.total,
            "type_accuracy": self.correct_type / self.total,
            "face_accuracy": self.correct_face / self.total,
        }
