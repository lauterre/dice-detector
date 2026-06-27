from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_):
        return iterable

from .dataset import DiceDetectionDataset, detection_collate, load_class_names
from .losses import YoloLikeLoss
from .metrics import DetectionStats
from .models import YoloLikeDetector
from .models.yolo_like import predict_single
from .utils import ensure_dir, load_yaml, resolve_device, seed_everything


def archive_existing_run(output_dir: Path, enabled: bool = True) -> None:
    if not enabled:
        return
    run_files = [output_dir / name for name in ["best.pt", "metrics_history.jsonl", "summary.json"]]
    existing = [path for path in run_files if path.exists()]
    if not existing:
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_dir = output_dir / "previous_runs" / stamp
    archive_dir.mkdir(parents=True, exist_ok=True)
    for path in existing:
        shutil.move(str(path), str(archive_dir / path.name))
    print(f"Archived existing run files to {archive_dir}")


def select_stratified_rows(
    rows: list[dict],
    fraction: float,
    seed: int,
    min_examples_per_class: int = 1,
) -> list[dict]:
    """Return a reproducible class-stratified subset for quick experiments."""
    if fraction >= 1.0:
        return rows
    if fraction <= 0:
        raise ValueError("train_fraction must be > 0")

    rng = random.Random(seed)
    by_class: dict[str, list[dict]] = {}
    for row in rows:
        by_class.setdefault(str(row["class_name"]), []).append(row)

    selected: list[dict] = []
    for class_rows in by_class.values():
        shuffled = list(class_rows)
        rng.shuffle(shuffled)
        keep = max(min_examples_per_class, int(math.ceil(len(shuffled) * fraction)))
        selected.extend(shuffled[: min(keep, len(shuffled))])
    rng.shuffle(selected)
    return selected


def evaluate_detector(
    model: YoloLikeDetector,
    loader: DataLoader,
    device: torch.device,
    class_names: list[str],
    image_size: int,
) -> dict[str, float]:
    model.eval()
    stats = DetectionStats()
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            outputs = model(images)
            for i in range(images.shape[0]):
                sample_outputs = [out[i:i + 1] for out in outputs]
                pred_boxes, scores, labels = predict_single(sample_outputs)
                pred_box = pred_boxes[0].cpu()
                true_box = (targets[i]["boxes"][0] / float(image_size)).cpu()
                stats.update(pred_box, int(labels[0].cpu()), true_box, int(targets[i]["labels"][0]), class_names)
    return stats.summary()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO-like detector from scratch.")
    parser.add_argument("--config", default="configs/detector_yololike.yaml")
    parser.add_argument("--resume", default="", help="Checkpoint path to resume from, usually a run's last.pt.")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    resume_checkpoint = torch.load(args.resume, map_location="cpu") if args.resume else None
    if resume_checkpoint is not None:
        cfg = resume_checkpoint["config"]
    seed = int(cfg["seed"])
    seed_everything(seed)
    device = resolve_device(cfg.get("device", "auto"))
    output_dir = ensure_dir(cfg["output_dir"])
    archive_existing_run(output_dir, enabled=bool(cfg.get("archive_existing_run", True)) and resume_checkpoint is None)
    image_size = int(cfg["data"]["image_size"])
    history_path = output_dir / "metrics_history.jsonl"
    summary_path = output_dir / "summary.json"
    last_path = output_dir / "last.pt"
    progress_path = output_dir / "training_state.json"

    class_names = load_class_names(Path(cfg["data"]["train_manifest"]).parent / "class_names.json")
    train_ds = DiceDetectionDataset(
        cfg["data"]["train_manifest"],
        image_size=image_size,
        augment=bool(cfg["data"].get("train_augment", cfg["data"].get("augment", True))),
        composite_prob=float(cfg["data"].get("train_composite_prob", cfg["data"].get("composite_prob", 0.0))),
        textures_dir=cfg["data"].get("train_textures_dir"),
        texture_prob=float(cfg["data"].get("train_texture_prob", 0.85)),
        background_mode=str(cfg["data"].get("train_background_mode", "mixed")),
    )
    train_fraction = float(cfg["data"].get("train_fraction", 1.0))
    min_examples_per_class = int(cfg["data"].get("min_examples_per_class", 1))
    full_train_rows = len(train_ds.rows)
    train_ds.rows = select_stratified_rows(
        train_ds.rows,
        fraction=train_fraction,
        seed=seed,
        min_examples_per_class=min_examples_per_class,
    )
    valid_ds = DiceDetectionDataset(cfg["data"]["valid_manifest"], image_size=image_size, augment=False)
    train_loader = DataLoader(
        train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True,
        num_workers=cfg["data"].get("num_workers", 0), pin_memory=device.type == "cuda",
        collate_fn=detection_collate,
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
        num_workers=cfg["data"].get("num_workers", 0), pin_memory=device.type == "cuda",
        collate_fn=detection_collate,
    )

    model = YoloLikeDetector(
        num_classes=len(class_names),
        base_channels=int(cfg["model"]["base_channels"]),
        num_scales=int(cfg["model"].get("num_scales", 3)),
        dropout=float(cfg["model"].get("dropout", 0.0)),
    ).to(device)
    criterion = YoloLikeLoss(
        num_classes=len(class_names),
        image_size=image_size,
        bbox_weight=float(cfg["train"]["bbox_loss_weight"]),
        obj_weight=float(cfg["train"]["objectness_loss_weight"]),
        cls_weight=float(cfg["train"]["class_loss_weight"]),
        cls_label_smoothing=float(cfg["train"].get("class_label_smoothing", 0.0)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["train"]["learning_rate"]), weight_decay=float(cfg["train"]["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(cfg["train"]["epochs"])), eta_min=float(cfg["train"]["min_learning_rate"])
    )

    best_score = -1.0
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    stale = 0
    start_epoch = 1
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
        scheduler.load_state_dict(resume_checkpoint["scheduler_state"])
        best_score = float(resume_checkpoint.get("best_metric", -1.0))
        best_epoch = int(resume_checkpoint.get("best_epoch", 0))
        best_metrics = dict(resume_checkpoint.get("best_metrics", {}))
        stale = int(resume_checkpoint.get("stale_epochs", 0))
        start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
        print(f"Resuming from {args.resume} at epoch {start_epoch}")
    started_at = time.time()
    if history_path.exists() and resume_checkpoint is None:
        history_path.unlink()
    cuda_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    print(
        f"device={device} torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
        f"torch_cuda={torch.version.cuda} cuda_device={cuda_name}"
    )
    print(
        f"train_rows={len(train_ds.rows)}/{full_train_rows} train_fraction={train_fraction:.3f} "
        f"valid_rows={len(valid_ds)} image_size={image_size} augment={train_ds.augment} "
        f"composite_prob={train_ds.composite_prob} background_mode={train_ds.background_mode} "
        f"dropout={float(cfg['model'].get('dropout', 0.0)):.3f} "
        f"label_smoothing={float(cfg['train'].get('class_label_smoothing', 0.0)):.3f}"
    )
    for epoch in range(start_epoch, int(cfg["train"]["epochs"]) + 1):
        model.train()
        running = 0.0
        batches = 0
        for images, targets in tqdm(train_loader, desc=f"detector epoch {epoch}"):
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss, logs = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            running += logs["loss"]
            batches += 1
        scheduler.step()

        metrics = evaluate_detector(model, valid_loader, device, class_names, image_size)
        score = (
            metrics["map50_95_proxy"] * 0.40
            + metrics.get("class_macro_f1", metrics["class_accuracy"]) * 0.40
            + metrics.get("type_macro_f1", metrics["type_accuracy"]) * 0.20
        )
        epoch_record = {
            "epoch": epoch,
            "train_loss": running / max(batches, 1),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "primary_score": score,
            **metrics,
        }
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(epoch_record, ensure_ascii=False) + "\n")
        print(
            f"epoch={epoch} train_loss={running / max(batches, 1):.4f} "
            f"mean_iou={metrics['mean_iou']:.4f} ap50={metrics['ap50_proxy']:.4f} "
            f"map50_95={metrics['map50_95_proxy']:.4f} "
            f"class_acc={metrics['class_accuracy']:.4f} type_acc={metrics['type_accuracy']:.4f} "
            f"face_acc={metrics['face_accuracy']:.4f} "
            f"class_f1={metrics.get('class_macro_f1', 0.0):.4f} type_f1={metrics.get('type_macro_f1', 0.0):.4f}"
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = metrics
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "class_names": class_names,
                    "config": cfg,
                    "best_metric": best_score,
                    "metrics": metrics,
                },
                output_dir / "best.pt",
            )
        else:
            stale += 1
        checkpoint = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "class_names": class_names,
            "config": cfg,
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_metric": best_score,
            "best_metrics": best_metrics,
            "last_metrics": metrics,
            "stale_epochs": stale,
        }
        torch.save(checkpoint, last_path)
        progress_path.write_text(
            json.dumps(
                {
                    "status": "running",
                    "epoch": epoch,
                    "epochs": int(cfg["train"]["epochs"]),
                    "best_epoch": best_epoch,
                    "best_metric": best_score,
                    "last_path": str(last_path),
                    "best_path": str(output_dir / "best.pt"),
                    "history_path": str(history_path),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if stale >= int(cfg["train"]["patience"]):
            print("Early stopping.")
            break
    summary = {
        "config": args.config,
        "output_dir": str(output_dir),
        "seed": seed,
        "train_rows": len(train_ds.rows),
        "full_train_rows": full_train_rows,
        "train_fraction": train_fraction,
        "valid_rows": len(valid_ds),
        "best_epoch": best_epoch,
        "best_metric": best_score,
        "best_metrics": best_metrics,
        "elapsed_minutes": (time.time() - started_at) / 60.0,
        "history_path": str(history_path),
        "best_path": str(output_dir / "best.pt"),
        "last_path": str(last_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    progress_path.write_text(json.dumps({"status": "complete", **summary}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
