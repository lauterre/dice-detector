from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .augmentation import map_box_from_letterbox, resize_pad_image_and_box
from .dataset import image_to_tensor
from .models import YoloLikeDetector
from .models.yolo_like import predict_single
from .utils import resolve_device


class DicePredictor:
    def __init__(self, checkpoint_path: str | Path, device: str = "auto") -> None:
        self.device = resolve_device(device)
        try:
            self.checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        except TypeError:
            self.checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.class_names = self.checkpoint["class_names"]
        self.image_size = int(self.checkpoint["config"]["data"]["image_size"])
        self.model = YoloLikeDetector(
            num_classes=len(self.class_names),
            base_channels=int(self.checkpoint["config"]["model"]["base_channels"]),
            num_scales=int(self.checkpoint["config"]["model"].get("num_scales", 3)),
            dropout=float(self.checkpoint["config"]["model"].get("dropout", 0.0)),
        ).to(self.device)
        self.model.load_state_dict(self.checkpoint["model_state"])
        self.model.eval()

    def predict_array(self, image_rgb: np.ndarray) -> dict:
        h, w = image_rgb.shape[:2]
        resized, _ = resize_pad_image_and_box(image_rgb, [0, 0, w, h], self.image_size)
        tensor = image_to_tensor(resized).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(tensor)
            boxes, scores, labels = predict_single(outputs)
        box = boxes[0].cpu().numpy()
        box_px = box * float(self.image_size)
        xyxy = map_box_from_letterbox(box_px, w, h, self.image_size)
        label_id = int(labels[0].cpu())
        class_name = self.class_names[label_id]
        die_type, face_value = class_name.split("_", 1)
        return {
            "bbox": xyxy,
            "score": float(scores[0].cpu()),
            "class_id": label_id,
            "class_name": class_name,
            "die_type": die_type,
            "face_value": int(face_value),
        }

    def predict_path(self, image_path: str | Path) -> dict:
        image = np.array(Image.open(image_path).convert("RGB"))
        return self.predict_array(image)


def draw_prediction(image_rgb: np.ndarray, pred: dict) -> np.ndarray:
    out = image_rgb.copy()
    x1, y1, x2, y2 = pred["bbox"]
    cv2.rectangle(out, (x1, y1), (x2, y2), (30, 220, 80), 2)
    label = f"{pred['class_name']} {pred['score']:.2f}"
    cv2.putText(out, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 220, 80), 2)
    return out
