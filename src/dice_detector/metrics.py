from __future__ import annotations

from collections import Counter
from typing import Hashable, Sequence

import torch
from sklearn.metrics import balanced_accuracy_score, f1_score

from .utils import box_iou_xyxy


def single_object_detection_f1(
    y_true: Sequence[Hashable],
    y_pred: Sequence[Hashable],
    matched: Sequence[bool],
    labels: Sequence[Hashable],
) -> dict[str, float]:
    """F1 for one GT and one emitted prediction per image, at a fixed IoU.

    A TP requires both the correct label and sufficient overlap. An unmatched
    prediction contributes an FP to its predicted class and an FN to the GT
    class. This differs from classification with rejected predictions, where
    an unmatched box is replaced by a sentinel outside the evaluated classes.
    """
    if not (len(y_true) == len(y_pred) == len(matched)):
        raise ValueError("Labels and IoU matches must have the same length")
    support = Counter(y_true)
    emitted = Counter(y_pred)
    tp = Counter(t for t, p, ok in zip(y_true, y_pred, matched) if ok and t == p)
    f1 = {label: 2 * tp[label] / (support[label] + emitted[label])
          if support[label] + emitted[label] else 0.0 for label in labels}
    total = sum(support[label] for label in labels)
    return {
        "macro_f1": sum(f1.values()) / max(len(labels), 1),
        "weighted_f1": sum(f1[label] * support[label] for label in labels) / max(total, 1),
    }


class DetectionStats:
    def __init__(self) -> None:
        self.ious: list[float] = []
        self.correct_class = 0
        self.correct_type = 0
        self.correct_face = 0
        self.total = 0
        self.true_class_labels: list[int] = []
        self.pred_class_labels: list[int] = []
        self.true_type_labels: list[int] = []
        self.pred_type_labels: list[int] = []
        self.true_face_labels: list[int] = []
        self.pred_face_labels: list[int] = []
        self.type_to_id: dict[str, int] = {}
        self.face_to_id: dict[str, int] = {}
        self.raw_class_labels: list[int] = []
        self.raw_type_labels: list[int] = []
        self.raw_face_labels: list[int] = []
        self.class_labels: list[int] = []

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
        if true_type not in self.type_to_id:
            self.type_to_id[true_type] = len(self.type_to_id)
        if pred_type not in self.type_to_id:
            self.type_to_id[pred_type] = len(self.type_to_id)
        if true_face not in self.face_to_id:
            self.face_to_id[true_face] = len(self.face_to_id)
        if pred_face not in self.face_to_id:
            self.face_to_id[pred_face] = len(self.face_to_id)

        self.true_class_labels.append(true_label)
        self.class_labels = list(range(len(class_names)))
        self.raw_class_labels.append(pred_label)
        self.raw_type_labels.append(self.type_to_id[pred_type])
        self.raw_face_labels.append(self.face_to_id[pred_face])
        self.pred_class_labels.append(pred_label if matched else -1)
        self.true_type_labels.append(self.type_to_id[true_type])
        self.pred_type_labels.append(self.type_to_id[pred_type] if matched else -1)
        self.true_face_labels.append(self.face_to_id[true_face])
        self.pred_face_labels.append(self.face_to_id[pred_face] if matched else -1)

        if matched and pred_type == true_type:
            self.correct_type += 1
        if matched and pred_face == true_face:
            self.correct_face += 1

    @staticmethod
    def _f1_and_balanced_accuracy(y_true: list[int], y_pred: list[int], labels: list[int]) -> dict[str, float]:
        if not y_true:
            return {"macro_f1": 0.0, "weighted_f1": 0.0, "balanced_accuracy": 0.0}
        return {
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        }

    def summary(self) -> dict[str, float]:
        if self.total == 0:
            return {"mean_iou": 0.0, "ap50_proxy": 0.0, "class_accuracy": 0.0}
        ious = torch.tensor(self.ious)
        thresholds = torch.arange(0.50, 1.00, 0.05)
        map_proxy = torch.stack([(ious >= t).float().mean() for t in thresholds]).mean()
        class_scores = self._f1_and_balanced_accuracy(
            self.true_class_labels,
            self.pred_class_labels,
            labels=self.class_labels,
        )
        type_scores = self._f1_and_balanced_accuracy(
            self.true_type_labels,
            self.pred_type_labels,
            labels=list(range(len(self.type_to_id))),
        )
        face_scores = self._f1_and_balanced_accuracy(
            self.true_face_labels,
            self.pred_face_labels,
            labels=list(range(len(self.face_to_id))),
        )
        result = {
            "mean_iou": float(ious.mean()),
            "ap50_proxy": float((ious >= 0.5).float().mean()),
            "map50_95_proxy": float(map_proxy),
            "class_accuracy": self.correct_class / self.total,
            "type_accuracy": self.correct_type / self.total,
            "face_accuracy": self.correct_face / self.total,
            "class_macro_f1": class_scores["macro_f1"],
            "class_weighted_f1": class_scores["weighted_f1"],
            "class_balanced_accuracy": class_scores["balanced_accuracy"],
            "type_macro_f1": type_scores["macro_f1"],
            "type_weighted_f1": type_scores["weighted_f1"],
            "type_balanced_accuracy": type_scores["balanced_accuracy"],
            "face_macro_f1": face_scores["macro_f1"],
            "face_weighted_f1": face_scores["weighted_f1"],
            "face_balanced_accuracy": face_scores["balanced_accuracy"],
        }
        # Preserve the historical keys for saved runs/notebooks. These are
        # rejection-based classification scores, NOT conventional detection F1.
        matched = [iou >= 0.5 for iou in self.ious]
        for kind, truth, raw, labels, rejected in (
            ("class", self.true_class_labels, self.raw_class_labels, self.class_labels, class_scores),
            ("type", self.true_type_labels, self.raw_type_labels, list(range(len(self.type_to_id))), type_scores),
            ("face", self.true_face_labels, self.raw_face_labels, list(range(len(self.face_to_id))), face_scores),
        ):
            detection = single_object_detection_f1(truth, raw, matched, labels)
            for averaging in ("macro_f1", "weighted_f1"):
                result[f"{kind}_{averaging}_rejected_iou50"] = rejected[averaging]
                result[f"{kind}_detection_{averaging}_iou50"] = detection[averaging]
        return result
