from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Rectangle
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .augmentation import map_box_from_letterbox
from .dataset import DiceDetectionDataset, detection_collate, resolve_image_path
from .models import YoloLikeDetector
from .metrics import single_object_detection_f1
from .models.yolo_like import predict_single
from .utils import box_iou_xyxy, resolve_device


def split_class_name(name: str) -> tuple[str, int]:
    die_name, face = name.split("_", 1)
    return die_name, int(face)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[YoloLikeDetector, dict[str, Any], list[str]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    class_names = list(checkpoint["class_names"])
    model = YoloLikeDetector(
        num_classes=len(class_names),
        base_channels=int(config["model"]["base_channels"]),
        num_scales=int(config["model"].get("num_scales", 3)),
        dropout=float(config["model"].get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, config, class_names


def run_predictions(
    checkpoint_path: Path,
    manifest_path: Path,
    device_name: str,
    batch_size: int,
    num_workers: int,
    limit: int | None,
) -> tuple[pd.DataFrame, list[str], int, str]:
    device = resolve_device(device_name)
    model, config, class_names = load_model(checkpoint_path, device)
    image_size = int(config["data"]["image_size"])
    dataset: DiceDetectionDataset | Subset = DiceDetectionDataset(
        manifest_path,
        image_size=image_size,
        augment=False,
    )
    if limit is not None:
        dataset = Subset(dataset, range(min(limit, len(dataset))))

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate,
        pin_memory=device.type == "cuda",
    )

    records: list[dict[str, Any]] = []
    with torch.inference_mode():
        for images, targets in tqdm(loader, desc=f"Evaluating {manifest_path.stem}"):
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            for index, target in enumerate(targets):
                sample_outputs = [output[index:index + 1] for output in outputs]
                pred_boxes, scores, labels = predict_single(sample_outputs)
                pred_box_norm = pred_boxes[0].detach().cpu()
                true_box_norm = (target["boxes"][0] / float(image_size)).detach().cpu()
                iou = float(
                    box_iou_xyxy(pred_box_norm.view(1, 4), true_box_norm.view(1, 4))[0, 0]
                )

                true_id = int(target["labels"][0])
                pred_id = int(labels[0].detach().cpu())
                true_class = class_names[true_id]
                pred_class = class_names[pred_id]
                true_type, true_face = split_class_name(true_class)
                pred_type, pred_face = split_class_name(pred_class)
                matched_iou50 = iou >= 0.50

                original_height = int(target["orig_size"][0])
                original_width = int(target["orig_size"][1])
                pred_box_original = map_box_from_letterbox(
                    (pred_box_norm.numpy() * image_size).tolist(),
                    original_width,
                    original_height,
                    image_size,
                )
                true_box_original = map_box_from_letterbox(
                    (true_box_norm.numpy() * image_size).tolist(),
                    original_width,
                    original_height,
                    image_size,
                )

                class_correct = pred_class == true_class
                type_correct = pred_type == true_type
                face_correct = pred_face == true_face
                if matched_iou50 and class_correct:
                    error_category = "correct"
                elif not matched_iou50 and class_correct:
                    error_category = "localization_only"
                elif matched_iou50 and not class_correct:
                    error_category = "classification_only"
                else:
                    error_category = "localization_and_classification"

                records.append(
                    {
                        "image_path": target["image_path"],
                        "true_class": true_class,
                        "pred_class": pred_class,
                        "true_type": true_type,
                        "pred_type": pred_type,
                        "true_face": true_face,
                        "pred_face": pred_face,
                        "score": float(scores[0].detach().cpu()),
                        "iou": iou,
                        "matched_iou50": matched_iou50,
                        "class_correct": class_correct,
                        "type_correct": type_correct,
                        "face_correct": face_correct,
                        "class_correct_iou50": matched_iou50 and class_correct,
                        "type_correct_iou50": matched_iou50 and type_correct,
                        "face_correct_iou50": matched_iou50 and face_correct,
                        "error_category": error_category,
                        "true_x1": true_box_original[0],
                        "true_y1": true_box_original[1],
                        "true_x2": true_box_original[2],
                        "true_y2": true_box_original[3],
                        "pred_x1": pred_box_original[0],
                        "pred_y1": pred_box_original[1],
                        "pred_x2": pred_box_original[2],
                        "pred_y2": pred_box_original[3],
                    }
                )

    return pd.DataFrame(records), class_names, image_size, str(device)


def proxy_map(ious: pd.Series) -> float:
    thresholds = np.arange(0.50, 1.00, 0.05)
    return float(np.mean([(ious >= threshold).mean() for threshold in thresholds]))


def compute_summary(
    predictions: pd.DataFrame,
    class_names: list[str],
    checkpoint_path: Path,
    manifest_path: Path,
    image_size: int,
    device: str,
) -> dict[str, Any]:
    type_labels = sorted(
        {split_class_name(name)[0] for name in class_names},
        key=lambda name: int(name.removeprefix("d")),
    )
    face_labels = sorted({split_class_name(name)[1] for name in class_names})
    strict_class_predictions = predictions["pred_class"].where(
        predictions["matched_iou50"], "__no_iou50_match__"
    )
    strict_type_predictions = predictions["pred_type"].where(
        predictions["matched_iou50"], "__no_iou50_match__"
    )
    strict_face_predictions = predictions["pred_face"].astype(str).where(
        predictions["matched_iou50"], "__no_iou50_match__"
    )

    summary: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "manifest": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "device": device,
        "image_size": image_size,
        "rows": int(len(predictions)),
        "mean_iou": float(predictions["iou"].mean()),
        "median_iou": float(predictions["iou"].median()),
        "iou_zero_count": int((predictions["iou"] <= 1e-9).sum()),
        "ap50_proxy": float(predictions["matched_iou50"].mean()),
        "map50_95_proxy": proxy_map(predictions["iou"]),
        "class_accuracy_iou50": float(predictions["class_correct_iou50"].mean()),
        "type_accuracy_iou50": float(predictions["type_correct_iou50"].mean()),
        "face_accuracy_iou50": float(predictions["face_correct_iou50"].mean()),
        "class_accuracy": float(predictions["class_correct"].mean()),
        "type_accuracy": float(predictions["type_correct"].mean()),
        "face_accuracy": float(predictions["face_correct"].mean()),
        "class_macro_f1": float(
            f1_score(
                predictions["true_class"],
                predictions["pred_class"],
                labels=class_names,
                average="macro",
                zero_division=0,
            )
        ),
        "class_weighted_f1": float(
            f1_score(
                predictions["true_class"],
                predictions["pred_class"],
                labels=class_names,
                average="weighted",
                zero_division=0,
            )
        ),
        "class_balanced_accuracy": float(
            balanced_accuracy_score(predictions["true_class"], predictions["pred_class"])
        ),
        "type_macro_f1": float(
            f1_score(
                predictions["true_type"],
                predictions["pred_type"],
                labels=type_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "face_macro_f1": float(
            f1_score(
                predictions["true_face"],
                predictions["pred_face"],
                labels=face_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "class_macro_f1_iou50": float(
            f1_score(
                predictions["true_class"],
                strict_class_predictions,
                labels=class_names,
                average="macro",
                zero_division=0,
            )
        ),
        "type_macro_f1_iou50": float(
            f1_score(
                predictions["true_type"],
                strict_type_predictions,
                labels=type_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "face_macro_f1_iou50": float(
            f1_score(
                predictions["true_face"].astype(str),
                strict_face_predictions,
                labels=[str(value) for value in face_labels],
                average="macro",
                zero_division=0,
            )
        ),
        "error_categories": {
            str(key): {"count": int(value), "fraction": float(value / len(predictions))}
            for key, value in predictions["error_category"].value_counts().items()
        },
    }
    for kind, labels in (("class", class_names), ("type", type_labels), ("face", face_labels)):
        # The existing *_macro_f1_iou50 keys remain compatibility aliases for
        # the rejection-based selection metric. Use explicit names in reports.
        summary[f"{kind}_macro_f1_rejected_iou50"] = summary[f"{kind}_macro_f1_iou50"]
        detection = single_object_detection_f1(
            predictions[f"true_{kind}"].tolist(),
            predictions[f"pred_{kind}"].tolist(),
            predictions["matched_iou50"].tolist(),
            labels,
        )
        for averaging, value in detection.items():
            summary[f"{kind}_detection_{averaging}_iou50"] = value
    summary["selection_score_rejected_iou50"] = (
        0.4 * summary["map50_95_proxy"]
        + 0.4 * summary["class_macro_f1_rejected_iou50"]
        + 0.2 * summary["type_macro_f1_rejected_iou50"]
    )
    summary["metric_definitions"] = {
        "classification": "No IoU gating; used by the classification confusion matrices.",
        "rejected_iou50": "IoU < 0.50 replaces the predicted label with an excluded rejection sentinel; used for model selection.",
        "detection_iou50": "One emitted prediction per image; unmatched boxes count as FP and unmatched GT as FN. TP requires IoU >= 0.50 and the correct label.",
        "legacy_aliases": "*_macro_f1_iou50 are aliases of *_macro_f1_rejected_iou50, not detection F1.",
    }
    return summary


def grouped_metrics(group: pd.DataFrame) -> pd.Series:
    return pd.Series(
        {
            "images": len(group),
            "mean_iou": group["iou"].mean(),
            "median_iou": group["iou"].median(),
            "ap50_proxy": group["matched_iou50"].mean(),
            "map50_95_proxy": proxy_map(group["iou"]),
            "class_accuracy_iou50": group["class_correct_iou50"].mean(),
            "type_accuracy_iou50": group["type_correct_iou50"].mean(),
            "face_accuracy_iou50": group["face_correct_iou50"].mean(),
            "class_accuracy": group["class_correct"].mean(),
            "type_accuracy": group["type_correct"].mean(),
            "face_accuracy": group["face_correct"].mean(),
        }
    )


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: pd.Series,
    labels: list[Any],
    output_path: Path,
    title: str,
    size: tuple[float, float],
    normalize: str | None = None,
    include_values: bool = True,
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    fig, ax = plt.subplots(figsize=size)
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=labels)
    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=True,
        xticks_rotation=90,
        values_format=".2f" if normalize else "d",
        include_values=include_values,
    )
    ax.set_title(title, fontsize=14, pad=14)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Etiqueta real")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_prediction(row: pd.Series) -> np.ndarray | None:
    image = cv2.imread(str(resolve_image_path(row["image_path"])))
    if image is None:
        return None
    true_box = tuple(int(row[key]) for key in ("true_x1", "true_y1", "true_x2", "true_y2"))
    pred_box = tuple(int(row[key]) for key in ("pred_x1", "pred_y1", "pred_x2", "pred_y2"))
    cv2.rectangle(image, true_box[:2], true_box[2:], (40, 180, 40), 4)
    cv2.rectangle(image, pred_box[:2], pred_box[2:], (0, 140, 255), 4)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_error_grid(errors: pd.DataFrame, output_path: Path, limit: int, columns: int = 4) -> None:
    selected = errors.head(limit)
    if selected.empty:
        return
    rows = int(np.ceil(len(selected) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.4 * columns, 4.7 * rows), facecolor="white")
    axes_array = np.atleast_1d(axes).ravel()
    for ax, (_, row) in zip(axes_array, selected.iterrows()):
        image = draw_prediction(row)
        if image is not None:
            ax.imshow(image)
        ax.set_title(
            f"Real: {row['true_class']}  |  Pred.: {row['pred_class']}\n"
            f"IoU={row['iou']:.2f}  score={row['score']:.2f}",
            fontsize=10,
        )
        ax.axis("off")
    for ax in axes_array[len(selected):]:
        ax.axis("off")
    fig.suptitle(
        "Errores del conjunto de test — GT en verde, predicción en naranja",
        fontsize=17,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def select_taxonomy_examples(predictions: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    selections: list[tuple[str, pd.Series]] = []
    candidates = [
        (
            "Predicción completamente correcta",
            predictions[predictions["class_correct_iou50"]].sort_values(
                ["iou", "score"], ascending=False
            ),
        ),
        (
            "Clase correcta, localización incorrecta",
            predictions[
                predictions["class_correct"] & ~predictions["matched_iou50"]
            ].sort_values(["iou", "score"], ascending=[True, False]),
        ),
        (
            "Tipo correcto, resultado incorrecto",
            predictions[
                predictions["matched_iou50"]
                & predictions["type_correct"]
                & ~predictions["face_correct"]
            ].sort_values(["score", "iou"], ascending=False),
        ),
        (
            "Tipo de dado incorrecto",
            predictions[
                predictions["matched_iou50"] & ~predictions["type_correct"]
            ].sort_values(["score", "iou"], ascending=False),
        ),
    ]
    for title, rows in candidates:
        if not rows.empty:
            selections.append((title, rows.iloc[0]))
    return selections


def save_taxonomy(predictions: pd.DataFrame, output_path: Path) -> None:
    examples = select_taxonomy_examples(predictions)
    if not examples:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 12), facecolor="white")
    axes_array = axes.ravel()
    for ax, (title, row) in zip(axes_array, examples):
        image = draw_prediction(row)
        if image is not None:
            ax.imshow(image)
        ax.set_title(
            f"{title}\nReal: {row['true_class']} · Pred.: {row['pred_class']} · IoU={row['iou']:.2f}",
            fontsize=11,
            fontweight="semibold",
        )
        ax.axis("off")
    for ax in axes_array[len(examples):]:
        ax.axis("off")
    legend_handles = [
        Rectangle((0, 0), 1, 1, fill=False, edgecolor=(40 / 255, 180 / 255, 40 / 255), linewidth=3, label="Ground truth"),
        Rectangle((0, 0), 1, 1, fill=False, edgecolor=(1.0, 140 / 255, 0), linewidth=3, label="Predicción"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, fontsize=11)
    fig.suptitle("Taxonomía visual de resultados sobre test", fontsize=18, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a frozen checkpoint on an explicit manifest and generate split-specific artifacts."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split-name", default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--error-limit", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None, help="Diagnostic only; omit for the final evaluation.")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.split_name

    predictions, class_names, image_size, device = run_predictions(
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        device_name=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        limit=args.limit,
    )
    predictions.to_csv(output_dir / f"{prefix}_predictions.csv", index=False)

    summary = compute_summary(
        predictions,
        class_names,
        checkpoint_path,
        manifest_path,
        image_size,
        device,
    )
    summary["split_name"] = prefix
    summary["limited_evaluation"] = args.limit is not None
    (output_dir / f"{prefix}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(
        [{key: value for key, value in summary.items() if not isinstance(value, (dict, list))}]
    ).to_csv(output_dir / f"{prefix}_metrics.csv", index=False)

    by_type = predictions.groupby("true_type", sort=False).apply(grouped_metrics, include_groups=False)
    by_type = by_type.loc[sorted(by_type.index, key=lambda value: int(value.removeprefix("d")))]
    by_type.to_csv(output_dir / f"{prefix}_metrics_by_die_type.csv")
    predictions.groupby("true_class", sort=False).apply(
        grouped_metrics, include_groups=False
    ).to_csv(output_dir / f"{prefix}_metrics_by_class.csv")

    confusions = (
        predictions.loc[~predictions["class_correct"]]
        .groupby(["true_class", "pred_class"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    confusions.to_csv(output_dir / f"{prefix}_top_class_confusions.csv", index=False)
    predictions["error_category"].value_counts().rename_axis("category").reset_index(
        name="count"
    ).assign(fraction=lambda frame: frame["count"] / len(predictions)).to_csv(
        output_dir / f"{prefix}_error_categories.csv", index=False
    )

    report = classification_report(
        predictions["true_class"],
        predictions["pred_class"],
        labels=class_names,
        output_dict=True,
        zero_division=0,
    )
    (output_dir / f"{prefix}_classification_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    type_labels = sorted(
        predictions["true_type"].unique(), key=lambda value: int(value.removeprefix("d"))
    )
    face_labels = sorted(predictions["true_face"].unique())
    save_confusion_matrix(
        predictions["true_class"],
        predictions["pred_class"],
        class_names,
        output_dir / f"{prefix}_confusion_matrix_class60.png",
        "Matriz de confusión de las 60 clases — test",
        size=(20, 20),
        include_values=False,
    )
    save_confusion_matrix(
        predictions["true_type"],
        predictions["pred_type"],
        type_labels,
        output_dir / f"{prefix}_confusion_matrix_type.png",
        "Matriz de confusión por tipo de dado — test",
        size=(8, 7),
    )
    save_confusion_matrix(
        predictions["true_type"],
        predictions["pred_type"],
        type_labels,
        output_dir / f"{prefix}_confusion_matrix_type_normalized.png",
        "Matriz de confusión normalizada por tipo — test",
        size=(8, 7),
        normalize="true",
    )
    save_confusion_matrix(
        predictions["true_face"],
        predictions["pred_face"],
        face_labels,
        output_dir / f"{prefix}_confusion_matrix_face.png",
        "Matriz de confusión por resultado visible — test",
        size=(12, 11),
        include_values=False,
    )

    errors = predictions.loc[~predictions["class_correct_iou50"]].copy()
    severity = {
        "localization_and_classification": 0,
        "localization_only": 1,
        "classification_only": 2,
        "correct": 3,
    }
    errors["severity"] = errors["error_category"].map(severity)
    errors = errors.sort_values(["severity", "iou", "score"], ascending=[True, True, False])
    errors.head(300).to_csv(output_dir / f"{prefix}_errors_top.csv", index=False)
    save_error_grid(
        errors,
        output_dir / f"{prefix}_errors_grid.png",
        limit=args.error_limit,
    )
    save_taxonomy(predictions, output_dir / f"{prefix}_error_taxonomy.png")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
