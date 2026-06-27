from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, balanced_accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from .dataset import DiceDetectionDataset, detection_collate
from .models import YoloLikeDetector
from .models.yolo_like import predict_single
from .utils import box_iou_xyxy


def plot_training_curves(history_path: Path, output_path: Path) -> None:
    history = pd.read_json(history_path, lines=True)
    metrics = [
        "train_loss",
        "mean_iou",
        "ap50_proxy",
        "map50_95_proxy",
        "class_accuracy",
        "type_accuracy",
        "face_accuracy",
        "class_macro_f1",
        "class_weighted_f1",
        "class_balanced_accuracy",
        "type_macro_f1",
        "face_macro_f1",
    ]
    cols = [col for col in metrics if col in history.columns]
    fig, axes = plt.subplots(len(cols), 1, figsize=(9, max(3, 2.5 * len(cols))), sharex=True)
    if len(cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        ax.plot(history["epoch"], history[col], marker="o", linewidth=1.5)
        ax.set_ylabel(col)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_predictions(run_dir: Path, checkpoint_name: str, batch_size: int, num_workers: int) -> pd.DataFrame:
    checkpoint_path = run_dir / checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cuda" if torch.cuda.is_available() else "cpu")
    cfg = checkpoint["config"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = checkpoint["class_names"]
    image_size = int(cfg["data"]["image_size"])
    model = YoloLikeDetector(
        num_classes=len(class_names),
        base_channels=int(cfg["model"]["base_channels"]),
        num_scales=int(cfg["model"].get("num_scales", 3)),
        dropout=float(cfg["model"].get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    valid_ds = DiceDetectionDataset(cfg["data"]["valid_manifest"], image_size=image_size, augment=False)
    loader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate,
        pin_memory=device.type == "cuda",
    )

    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            outputs = model(images)
            for i, target in enumerate(targets):
                pred_boxes, scores, labels = predict_single([out[i:i + 1] for out in outputs])
                pred_box = pred_boxes[0].detach().cpu()
                true_box = (target["boxes"][0] / float(image_size)).detach().cpu()
                iou = float(box_iou_xyxy(pred_box.view(1, 4), true_box.view(1, 4))[0, 0])
                true_id = int(target["labels"][0])
                pred_id = int(labels[0].detach().cpu())
                true_name = class_names[true_id]
                pred_name = class_names[pred_id]
                true_type, true_face = true_name.split("_", 1)
                pred_type, pred_face = pred_name.split("_", 1)
                records.append(
                    {
                        "image_path": target["image_path"],
                        "true_class": true_name,
                        "pred_class": pred_name,
                        "true_type": true_type,
                        "pred_type": pred_type,
                        "true_face": int(true_face),
                        "pred_face": int(pred_face),
                        "score": float(scores[0].detach().cpu()),
                        "iou": iou,
                        "matched_iou50": iou >= 0.5,
                        "class_correct_iou50": iou >= 0.5 and pred_id == true_id,
                        "type_correct_iou50": iou >= 0.5 and pred_type == true_type,
                        "face_correct_iou50": iou >= 0.5 and pred_face == true_face,
                    }
                )
    return pd.DataFrame(records)


def save_confusion(y_true: pd.Series, y_pred: pd.Series, labels: list[str], output_path: Path, title: str, size: int) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(size, size))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=90, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def make_error_grid(errors: pd.DataFrame, output_path: Path, limit: int = 40, tile: int = 220, cols: int = 5) -> None:
    rows = errors.head(limit).to_dict("records")
    if not rows:
        return
    grid_rows = int(np.ceil(len(rows) / cols))
    grid = np.full((grid_rows * tile, cols * tile, 3), 245, dtype=np.uint8)
    for idx, row in enumerate(rows):
        image = cv2.imread(str(row["image_path"]))
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        scale = min((tile - 36) / max(w, 1), (tile - 36) / max(h, 1))
        resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        text = f"{row['true_class']} -> {row['pred_class']} iou={row['iou']:.2f}"
        panel = np.full((tile, tile, 3), 255, dtype=np.uint8)
        y = 24
        x = (tile - resized.shape[1]) // 2
        panel[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        cv2.putText(panel, text[:34], (6, tile - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 30, 30), 1, cv2.LINE_AA)
        r = idx // cols
        c = idx % cols
        grid[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = panel
    cv2.imwrite(str(output_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate curves, validation predictions, confusion matrices and error grids for a trained run.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--error-limit", type=int, default=40)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    history_path = run_dir / "metrics_history.jsonl"
    if history_path.exists():
        plot_training_curves(history_path, run_dir / "training_curves.png")

    pred_df = run_predictions(run_dir, args.checkpoint, args.batch_size, args.num_workers)
    pred_df.to_csv(run_dir / "validation_predictions.csv", index=False)

    checkpoint = torch.load(run_dir / args.checkpoint, map_location="cpu")
    class_names = checkpoint["class_names"]
    save_confusion(
        pred_df["true_class"],
        pred_df["pred_class"],
        class_names,
        run_dir / "confusion_matrix_class60.png",
        "Class confusion matrix",
        size=18,
    )
    type_labels = sorted(pred_df["true_type"].unique(), key=lambda name: int(name.removeprefix("d")))
    save_confusion(
        pred_df["true_type"],
        pred_df["pred_type"],
        type_labels,
        run_dir / "confusion_matrix_type.png",
        "Die type confusion matrix",
        size=8,
    )

    errors = pred_df[~pred_df["class_correct_iou50"]].sort_values(["iou", "score"], ascending=[True, False])
    errors.head(300).to_csv(run_dir / "validation_errors_top.csv", index=False)
    make_error_grid(errors, run_dir / "validation_errors_grid.jpg", limit=args.error_limit)

    class_labels = checkpoint["class_names"]
    type_labels = sorted(pred_df["true_type"].unique(), key=lambda name: int(name.removeprefix("d")))
    face_labels = sorted(pred_df["true_face"].unique())

    summary = {
        "run_dir": str(run_dir),
        "checkpoint": args.checkpoint,
        "rows": len(pred_df),
        "mean_iou": float(pred_df["iou"].mean()),
        "class_accuracy_iou50": float(pred_df["class_correct_iou50"].mean()),
        "type_accuracy_iou50": float(pred_df["type_correct_iou50"].mean()),
        "face_accuracy_iou50": float(pred_df["face_correct_iou50"].mean()),
        "class_macro_f1": float(f1_score(pred_df["true_class"], pred_df["pred_class"], labels=class_labels, average="macro", zero_division=0)),
        "class_weighted_f1": float(f1_score(pred_df["true_class"], pred_df["pred_class"], labels=class_labels, average="weighted", zero_division=0)),
        "class_balanced_accuracy": float(balanced_accuracy_score(pred_df["true_class"], pred_df["pred_class"])),
        "type_macro_f1": float(f1_score(pred_df["true_type"], pred_df["pred_type"], labels=type_labels, average="macro", zero_division=0)),
        "face_macro_f1": float(f1_score(pred_df["true_face"], pred_df["pred_face"], labels=face_labels, average="macro", zero_division=0)),
        "outputs": [
            "training_curves.png",
            "validation_predictions.csv",
            "confusion_matrix_class60.png",
            "confusion_matrix_type.png",
            "validation_errors_top.csv",
            "validation_errors_grid.jpg",
        ],
    }
    (run_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
