from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import DiceDetectionDataset, detection_collate
from .metrics import DetectionStats
from .models import YoloLikeDetector
from .models.yolo_like import predict_single
from .utils import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO-like detector.")
    parser.add_argument("--checkpoint", default="runs/yolo_like_scratch/best.pt")
    parser.add_argument("--manifest", default="annotations/auto/valid_manifest.jsonl")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    class_names = checkpoint["class_names"]
    image_size = int(checkpoint["config"]["data"]["image_size"])
    model = YoloLikeDetector(
        num_classes=len(class_names),
        base_channels=int(checkpoint["config"]["model"]["base_channels"]),
        dropout=float(checkpoint["config"]["model"].get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    dataset = DiceDetectionDataset(args.manifest, image_size=image_size, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=detection_collate)
    stats = DetectionStats()
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            outputs = model(images)
            for i in range(images.shape[0]):
                pred_boxes, scores, labels = predict_single([out[i:i + 1] for out in outputs])
                true_box = targets[i]["boxes"][0] / float(image_size)
                stats.update(pred_boxes[0].cpu(), int(labels[0].cpu()), true_box.cpu(), int(targets[i]["labels"][0]), class_names)

    print(f"checkpoint={Path(args.checkpoint)}")
    for key, value in stats.summary().items():
        print(f"{key}={value:.4f}")


if __name__ == "__main__":
    main()
