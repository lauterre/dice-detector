from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .augmentation import resize_pad_image_and_box
from .dataset import image_to_tensor, resolve_image_path
from .models import DiceBoxTypeNet, DiceCropClassifier
from .models.simple_cnn import bbox_l1_giou_loss
from .utils import box_iou_xyxy, ensure_dir, load_yaml, read_jsonl, resolve_device, seed_everything


DIE_TYPES = ["d4", "d6", "d8", "d10", "d12", "d20"]


def xyxy_to_cxcywh_tensor(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dim=-1)


class BoxTypeDataset(Dataset):
    def __init__(self, manifest_path: str | Path, image_size: int, augment: bool = False) -> None:
        self.rows = read_jsonl(manifest_path)
        self.image_size = image_size
        self.augment = augment
        self.type_to_id = {name: idx for idx, name in enumerate(DIE_TYPES)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        image = np.array(Image.open(resolve_image_path(row["image_path"])).convert("RGB"))
        image, box = resize_pad_image_and_box(image, row["bbox"], self.image_size)
        if self.augment:
            if np.random.rand() < 0.65:
                alpha = float(np.random.uniform(0.80, 1.20))
                beta = float(np.random.uniform(-18, 18))
                image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if np.random.rand() < 0.20:
                image = cv2.GaussianBlur(image, (3, 3), 0)
        box_norm = torch.tensor(box, dtype=torch.float32) / float(self.image_size)
        target = {
            "box_cxcywh": xyxy_to_cxcywh_tensor(box_norm.unsqueeze(0)).squeeze(0),
            "box_xyxy": box_norm,
            "type_id": torch.tensor(self.type_to_id[str(row["die_name"])], dtype=torch.long),
            "die_name": str(row["die_name"]),
        }
        return {"image": image_to_tensor(image), "target": target}


class FaceCropDataset(Dataset):
    def __init__(self, manifest_path: str | Path, die_name: str, image_size: int, augment: bool = False) -> None:
        self.rows = [row for row in read_jsonl(manifest_path) if str(row["die_name"]) == die_name]
        self.die_name = die_name
        self.image_size = image_size
        self.augment = augment
        faces = sorted({int(row["face_value"]) for row in self.rows})
        self.face_to_id = {face: idx for idx, face in enumerate(faces)}
        self.id_to_face = {idx: face for face, idx in self.face_to_id.items()}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        image = np.array(Image.open(resolve_image_path(row["image_path"])).convert("RGB"))
        x1, y1, x2, y2 = [int(v) for v in row["bbox"]]
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        margin_x = int(round(w * 0.08))
        margin_y = int(round(h * 0.08))
        x1 = max(0, x1 - margin_x)
        y1 = max(0, y1 - margin_y)
        x2 = min(image.shape[1], x2 + margin_x)
        y2 = min(image.shape[0], y2 + margin_y)
        crop = image[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
        crop = cv2.resize(crop, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        if self.augment and np.random.rand() < 0.75:
            alpha = float(np.random.uniform(0.82, 1.18))
            beta = float(np.random.uniform(-14, 14))
            crop = np.clip(crop.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        return image_to_tensor(crop), torch.tensor(self.face_to_id[int(row["face_value"])], dtype=torch.long)


def collate_box_type(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, dict[str, Any]]:
    images = torch.stack([item["image"] for item in batch])
    targets = {
        "box_cxcywh": torch.stack([item["target"]["box_cxcywh"] for item in batch]),
        "box_xyxy": torch.stack([item["target"]["box_xyxy"] for item in batch]),
        "type_id": torch.stack([item["target"]["type_id"] for item in batch]),
    }
    return images, targets


def evaluate_box_type(model: DiceBoxTypeNet, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    total = 0
    correct_type = 0
    ious: list[float] = []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            target_boxes = targets["box_xyxy"].to(device)
            target_types = targets["type_id"].to(device)
            out = model(images)
            pred_boxes = torch.stack(
                [
                    out["bbox"][:, 0] - out["bbox"][:, 2] / 2,
                    out["bbox"][:, 1] - out["bbox"][:, 3] / 2,
                    out["bbox"][:, 0] + out["bbox"][:, 2] / 2,
                    out["bbox"][:, 1] + out["bbox"][:, 3] / 2,
                ],
                dim=1,
            ).clamp(0, 1)
            pred_types = out["type_logits"].argmax(dim=1)
            correct_type += int((pred_types == target_types).sum().item())
            total += images.shape[0]
            iou = box_iou_xyxy(pred_boxes, target_boxes).diag().detach().cpu()
            ious.extend(float(v) for v in iou)
    iou_tensor = torch.tensor(ious) if ious else torch.tensor([0.0])
    return {
        "mean_iou": float(iou_tensor.mean()),
        "ap50_proxy": float((iou_tensor >= 0.5).float().mean()),
        "type_accuracy": correct_type / max(total, 1),
    }


def train_box_type(cfg: dict[str, Any], device: torch.device, output_dir: Path) -> dict[str, Any]:
    data_cfg = cfg["data"]
    train_ds = BoxTypeDataset(data_cfg["train_manifest"], int(data_cfg["image_size"]), augment=bool(data_cfg.get("train_augment", True)))
    valid_ds = BoxTypeDataset(data_cfg["valid_manifest"], int(data_cfg["image_size"]), augment=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        num_workers=int(data_cfg.get("num_workers", 0)),
        collate_fn=collate_box_type,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 0)),
        collate_fn=collate_box_type,
    )
    model = DiceBoxTypeNet(num_types=len(DIE_TYPES), base_channels=int(cfg["model"].get("base_channels", 32))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["learning_rate"]), weight_decay=float(cfg["train"]["weight_decay"]))
    history_path = output_dir / "box_type_history.jsonl"
    best_score = -1.0
    best_metrics: dict[str, float] = {}
    if history_path.exists():
        history_path.unlink()
    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        model.train()
        running = defaultdict(float)
        batches = 0
        for images, targets in train_loader:
            images = images.to(device)
            target_box = targets["box_cxcywh"].to(device)
            target_type = targets["type_id"].to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(images)
            box_loss = bbox_l1_giou_loss(out["bbox"], target_box)
            type_loss = F.cross_entropy(out["type_logits"], target_type)
            loss = float(cfg["train"].get("bbox_loss_weight", 3.0)) * box_loss + type_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            running["loss"] += float(loss.detach().cpu())
            running["box_loss"] += float(box_loss.detach().cpu())
            running["type_loss"] += float(type_loss.detach().cpu())
            batches += 1
        metrics = evaluate_box_type(model, valid_loader, device)
        score = metrics["ap50_proxy"] * 0.5 + metrics["type_accuracy"] * 0.5
        record = {
            "epoch": epoch,
            "train_loss": running["loss"] / max(batches, 1),
            "box_loss": running["box_loss"] / max(batches, 1),
            "type_loss": running["type_loss"] / max(batches, 1),
            "primary_score": score,
            **metrics,
        }
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps({"stage": "box_type", **record}))
        if score > best_score:
            best_score = score
            best_metrics = metrics
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "die_types": DIE_TYPES,
                    "config": cfg,
                    "metrics": metrics,
                },
                output_dir / "box_type_best.pt",
            )
    return {"best_score": best_score, "best_metrics": best_metrics, "history_path": str(history_path)}


def evaluate_face_classifier(model: DiceCropClassifier, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            pred = model(images).argmax(dim=1)
            correct += int((pred == labels).sum().item())
            total += images.shape[0]
    return correct / max(total, 1)


def train_face_classifiers(cfg: dict[str, Any], device: torch.device, output_dir: Path) -> dict[str, Any]:
    data_cfg = cfg["data"]
    out: dict[str, Any] = {}
    for die_name in DIE_TYPES:
        train_ds = FaceCropDataset(data_cfg["train_manifest"], die_name, int(data_cfg.get("crop_image_size", 160)), augment=True)
        valid_ds = FaceCropDataset(data_cfg["valid_manifest"], die_name, int(data_cfg.get("crop_image_size", 160)), augment=False)
        if len(train_ds) == 0 or len(valid_ds) == 0:
            continue
        train_loader = DataLoader(train_ds, batch_size=int(cfg["face_train"]["batch_size"]), shuffle=True, num_workers=int(data_cfg.get("num_workers", 0)))
        valid_loader = DataLoader(valid_ds, batch_size=int(cfg["face_train"]["batch_size"]), shuffle=False, num_workers=int(data_cfg.get("num_workers", 0)))
        model = DiceCropClassifier(num_classes=len(train_ds.face_to_id), base_channels=int(cfg["model"].get("face_base_channels", 24))).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["face_train"]["learning_rate"]), weight_decay=float(cfg["face_train"]["weight_decay"]))
        best_acc = -1.0
        history_path = output_dir / f"{die_name}_face_history.jsonl"
        if history_path.exists():
            history_path.unlink()
        for epoch in range(1, int(cfg["face_train"]["epochs"]) + 1):
            model.train()
            running = 0.0
            batches = 0
            for images, labels in train_loader:
                images = images.to(device)
                labels = labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(images), labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                running += float(loss.detach().cpu())
                batches += 1
            acc = evaluate_face_classifier(model, valid_loader, device)
            record = {"epoch": epoch, "train_loss": running / max(batches, 1), "valid_accuracy": acc}
            with history_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            print(json.dumps({"stage": "face", "die_name": die_name, **record}))
            if acc > best_acc:
                best_acc = acc
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "die_name": die_name,
                        "face_to_id": train_ds.face_to_id,
                        "id_to_face": train_ds.id_to_face,
                        "config": cfg,
                        "valid_accuracy": acc,
                    },
                    output_dir / f"{die_name}_face_best.pt",
                )
        out[die_name] = {"best_accuracy": best_acc, "classes": train_ds.id_to_face, "history_path": str(history_path)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a two-stage dice pipeline: bbox+type, then face classifiers per die type.")
    parser.add_argument("--config", default="configs/experimentos/two_stage_simple.yaml")
    parser.add_argument("--skip-box-type", action="store_true")
    parser.add_argument("--skip-face", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed_everything(int(cfg.get("seed", 42)))
    device = resolve_device(str(cfg.get("device", "auto")))
    output_dir = ensure_dir(cfg["output_dir"])
    started = time.time()
    summary: dict[str, Any] = {"config": args.config, "output_dir": str(output_dir), "device": str(device)}
    if not args.skip_box_type:
        summary["box_type"] = train_box_type(cfg, device, output_dir)
    if not args.skip_face:
        summary["face_classifiers"] = train_face_classifiers(cfg, device, output_dir)
    summary["elapsed_minutes"] = (time.time() - started) / 60.0
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
