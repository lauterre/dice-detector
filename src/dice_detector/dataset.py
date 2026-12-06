from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .augmentation import augment_detection_sample, list_texture_images, resize_pad_image_and_box
from .utils import read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[2]

try:
    import albumentations as A
except ImportError:  # pragma: no cover - optional runtime dependency
    A = None


def load_class_names(path: str | Path) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resize_image_and_box(image: np.ndarray, box: list[float], size: int) -> tuple[np.ndarray, torch.Tensor]:
    resized, resized_box = resize_pad_image_and_box(image, box, size)
    return resized, torch.tensor(resized_box, dtype=torch.float32)


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    image = image.astype(np.float32) / 255.0
    return torch.from_numpy(image).permute(2, 0, 1).contiguous()


def resolve_image_path(path: str | Path) -> Path:
    image_path = Path(path)
    if image_path.is_absolute() or image_path.exists():
        return image_path
    return REPO_ROOT / image_path


def procedural_background(size: int) -> np.ndarray:
    base = np.random.randint(80, 220, size=(size, size, 3), dtype=np.uint8)
    noise = np.random.normal(0, 18, size=(size, size, 3)).astype(np.int16)
    bg = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if np.random.rand() < 0.7:
        bg = cv2.GaussianBlur(bg, (9, 9), 0)
    return bg


def composite_crop(image: np.ndarray, box: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
    size = image.shape[0]
    x1, y1, x2, y2 = [int(v) for v in box.tolist()]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(size, x2), min(size, y2)
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return image, box
    crop = image[y1:y2, x1:x2].copy()
    scale = float(np.random.uniform(0.75, 1.2))
    new_w = max(8, min(size - 2, int(crop.shape[1] * scale)))
    new_h = max(8, min(size - 2, int(crop.shape[0] * scale)))
    crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    max_x = max(1, size - new_w)
    max_y = max(1, size - new_h)
    nx1 = int(np.random.randint(0, max_x))
    ny1 = int(np.random.randint(0, max_y))
    bg = procedural_background(size)
    alpha = np.ones((new_h, new_w, 1), dtype=np.float32)
    alpha = cv2.GaussianBlur(alpha, (7, 7), 0)
    bg_patch = bg[ny1:ny1 + new_h, nx1:nx1 + new_w].astype(np.float32)
    blended = crop.astype(np.float32) * alpha + bg_patch * (1.0 - alpha)
    bg[ny1:ny1 + new_h, nx1:nx1 + new_w] = np.clip(blended, 0, 255).astype(np.uint8)
    new_box = torch.tensor([nx1, ny1, nx1 + new_w, ny1 + new_h], dtype=torch.float32)
    return bg, new_box


class DiceDetectionDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        image_size: int = 320,
        augment: bool = False,
        composite_prob: float = 0.0,
        textures_dir: str | Path | None = None,
        texture_prob: float = 0.85,
        background_mode: str = "mixed",
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root = Path(".")
        self.rows = read_jsonl(self.manifest_path)
        self.image_size = image_size
        self.augment = augment
        self.composite_prob = composite_prob if augment else 0.0
        self.texture_paths = list_texture_images(textures_dir) if augment and textures_dir else []
        self.texture_prob = texture_prob
        self.background_mode = background_mode
        self.albumentations = self._build_albumentations() if augment and A is not None else None

    @staticmethod
    def _build_albumentations():
        try:
            compression = A.ImageCompression(quality_lower=55, quality_upper=95, p=0.20)
        except TypeError:
            compression = A.ImageCompression(quality_range=(55, 95), p=0.20)
        return A.Compose(
            [
                A.Affine(
                    scale=(0.85, 1.15),
                    translate_percent=(-0.08, 0.08),
                    rotate=(-12, 12),
                    shear=(-4, 4),
                    p=0.70,
                ),
                A.Perspective(scale=(0.02, 0.06), p=0.20),
                A.RandomBrightnessContrast(p=0.55),
                A.HueSaturationValue(p=0.25),
                A.MotionBlur(blur_limit=5, p=0.15),
                A.GaussNoise(p=0.20),
                compression,
            ],
            bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"], min_visibility=0.25),
        )

    def __len__(self) -> int:
        return len(self.rows)

    def _augment(self, image: np.ndarray, box: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
        if not self.augment:
            return image, box
        if self.albumentations is not None:
            transformed = self.albumentations(image=image, bboxes=[box.tolist()], labels=[1])
            if transformed["bboxes"]:
                image = transformed["image"]
                box = torch.tensor(transformed["bboxes"][0], dtype=torch.float32)
        # Lightweight bbox-safe augmentations without requiring Albumentations at runtime.
        h, w = image.shape[:2]
        if np.random.rand() < 0.8:
            alpha = float(np.random.uniform(0.75, 1.25))
            beta = float(np.random.uniform(-20, 20))
            image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if np.random.rand() < 0.25:
            k = int(np.random.choice([3, 5]))
            image = cv2.GaussianBlur(image, (k, k), 0)
        if np.random.rand() < 0.6:
            tx = int(np.random.uniform(-0.08, 0.08) * w)
            ty = int(np.random.uniform(-0.08, 0.08) * h)
            mat = np.float32([[1, 0, tx], [0, 1, ty]])
            image = cv2.warpAffine(image, mat, (w, h), borderMode=cv2.BORDER_REFLECT101)
            box = box + torch.tensor([tx, ty, tx, ty], dtype=torch.float32)
            box[0::2] = box[0::2].clamp(0, w - 1)
            box[1::2] = box[1::2].clamp(0, h - 1)
        return image, box

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        if self.augment and self.composite_prob > 0 and np.random.rand() < self.composite_prob:
            row_for_aug = dict(row)
            row_for_aug["image_path"] = str(resolve_image_path(row["image_path"]))
            image, bbox, _ = augment_detection_sample(
                row_for_aug,
                output_size=self.image_size,
                texture_paths=self.texture_paths,
                texture_prob=self.texture_prob,
                background_mode=self.background_mode,
                seed=None,
            )
            box = torch.tensor(bbox, dtype=torch.float32)
        else:
            image = np.array(Image.open(resolve_image_path(row["image_path"])).convert("RGB"))
            actual_size = (image.shape[1], image.shape[0])
            if actual_size != (row["width"], row["height"]):
                raise ValueError(
                    f"Image/annotation size mismatch for {row['image_path']}: "
                    f"image={actual_size}, annotation={(row['width'], row['height'])}. "
                    "Synchronize the manifest before training or evaluating."
                )
            image, box = resize_image_and_box(image, row["bbox"], self.image_size)
        image, box = self._augment(image, box)
        target = {
            "boxes": box.unsqueeze(0),
            "labels": torch.tensor([int(row["class_id"])], dtype=torch.long),
            "image_id": torch.tensor([idx], dtype=torch.long),
            "orig_size": torch.tensor([row["height"], row["width"]], dtype=torch.long),
            "class_name": row["class_name"],
            "die_name": row["die_name"],
            "face_value": int(row["face_value"]),
            "image_path": row["image_path"],
        }
        return {"image": image_to_tensor(image), "target": target}


class DiceCropClassificationDataset(Dataset):
    def __init__(self, manifest_path: str | Path, image_size: int = 160, augment: bool = False) -> None:
        self.rows = read_jsonl(manifest_path)
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        image = np.array(Image.open(resolve_image_path(row["image_path"])).convert("RGB"))
        x1, y1, x2, y2 = [int(v) for v in row["bbox"]]
        crop = image[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
        crop = cv2.resize(crop, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        if self.augment and np.random.rand() < 0.8:
            alpha = float(np.random.uniform(0.8, 1.2))
            beta = float(np.random.uniform(-15, 15))
            crop = np.clip(crop.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        return image_to_tensor(crop), torch.tensor(int(row["class_id"]), dtype=torch.long)


def detection_collate(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    images = torch.stack([item["image"] for item in batch])
    targets = [item["target"] for item in batch]
    return images, targets
