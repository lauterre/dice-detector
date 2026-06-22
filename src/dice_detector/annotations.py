from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional progress bar
    def tqdm(iterable, **_: Any):
        return iterable

from .utils import ensure_dir, normalize_path, read_jsonl, write_jsonl, xyxy_to_cxcywh

DIE_RE = re.compile(r"^(d\d+)_(\d+)")


def parse_label_from_path(path: str | Path) -> tuple[str, int]:
    p = Path(path)
    match = DIE_RE.match(p.stem)
    if not match:
        raise ValueError(f"Cannot parse die label from {path}")
    return match.group(1), int(match.group(2))


def centered_score(box: tuple[int, int, int, int], width: int, height: int) -> float:
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    dx = abs(cx - width / 2) / max(width, 1)
    dy = abs(cy - height / 2) / max(height, 1)
    return 1.0 - min(1.0, (dx * dx + dy * dy) ** 0.5 * 2.0)


def clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2


def pad_box(box: tuple[int, int, int, int], width: int, height: int, pad: float = 0.06) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    px = int(round(bw * pad))
    py = int(round(bh * pad))
    return clamp_box((x1 - px, y1 - py, x2 + px, y2 + py), width, height)


def touches_border(box: tuple[int, int, int, int], width: int, height: int, margin: int = 2) -> int:
    x1, y1, x2, y2 = box
    return int(x1 <= margin) + int(y1 <= margin) + int(x2 >= width - margin) + int(y2 >= height - margin)


def is_bad_box(box: tuple[int, int, int, int], width: int, height: int) -> bool:
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    bbox_area_ratio = (bw * bh) / float(width * height)
    if bbox_area_ratio > 0.65:
        return True
    if touches_border(box, width, height) >= 3:
        return True
    if bw / max(width, 1) > 0.92 and bh / max(height, 1) > 0.92:
        return True
    return False


def contour_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int, float]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int, float]] = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area <= 0:
            continue
        x, y, w, h = cv2.boundingRect(c)
        boxes.append((x, y, x + w, y + h, area))
    return boxes


def candidate_masks(image_bgr: np.ndarray) -> list[np.ndarray]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    masks: list[np.ndarray] = []

    _, otsu_dark = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, otsu_light = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.extend([otsu_dark, otsu_light])

    adaptive = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 5
    )
    masks.append(adaptive)

    saturation = hsv[:, :, 1]
    _, sat_mask = cv2.threshold(saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(sat_mask)

    cleaned: list[np.ndarray] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for mask in masks:
        m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
        cleaned.append(m)
    return cleaned


def grabcut_box(image_bgr: np.ndarray) -> tuple[int, int, int, int]:
    h, w = image_bgr.shape[:2]
    margin_x = int(w * 0.12)
    margin_y = int(h * 0.12)
    rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)
    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(image_bgr, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype("uint8")
        boxes = contour_boxes(fg)
        if boxes:
            x1, y1, x2, y2, _ = max(boxes, key=lambda b: b[4])
            return pad_box((x1, y1, x2, y2), w, h, 0.04)
    except cv2.error:
        pass
    return margin_x, margin_y, w - margin_x, h - margin_y


def detect_die_bbox(image_bgr: np.ndarray) -> tuple[list[int], float, str]:
    h, w = image_bgr.shape[:2]
    best: tuple[int, int, int, int] | None = None
    best_conf = -1.0
    image_area = float(w * h)

    for mask in candidate_masks(image_bgr):
        for x1, y1, x2, y2, area in contour_boxes(mask):
            bw = x2 - x1
            bh = y2 - y1
            area_ratio = area / image_area
            bbox_area_ratio = (bw * bh) / image_area
            box = (x1, y1, x2, y2)
            if area_ratio < 0.015 or area_ratio > 0.55:
                continue
            if bbox_area_ratio < 0.02 or bbox_area_ratio > 0.65:
                continue
            if touches_border(box, w, h) >= 3:
                continue
            aspect = bw / max(bh, 1)
            if aspect < 0.35 or aspect > 2.4:
                continue
            fill = area / max(bw * bh, 1)
            area_preference = 1.0 - min(1.0, abs(bbox_area_ratio - 0.25) / 0.35)
            border_penalty = 0.12 * touches_border(box, w, h)
            score = (
                0.35 * area_preference
                + 0.35 * centered_score(box, w, h)
                + 0.20 * fill
                + 0.10 * min(1.0, area_ratio / 0.20)
                - border_penalty
            )
            if score > best_conf:
                best = box
                best_conf = score

    status = "auto"
    if best is None or best_conf < 0.10 or is_bad_box(best, w, h):
        best = grabcut_box(image_bgr)
        best_conf = max(best_conf, 0.25)
        status = "auto_grabcut"

    box = pad_box(best, w, h)
    if is_bad_box(tuple(box), w, h):
        status = "low_confidence"
    return [int(v) for v in box], float(max(0.0, min(1.0, best_conf * 4.0))), status


def read_source_manifest(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for row in rows:
        image_path = normalize_path(row["image_path"])
        if image_path in seen:
            continue
        seen.add(image_path)
        row["image_path"] = image_path
        deduped.append(row)
    return deduped


def class_names_from_rows(rows: list[dict[str, Any]]) -> list[str]:
    names = {f"{row['die_name']}_{int(row['face_value'])}" for row in rows}
    return sorted(names, key=lambda s: (int(s.split("_")[0][1:]), int(s.split("_")[1])))


def build_rows(rows: list[dict[str, Any]], root: Path, class_to_id: dict[str, int]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in tqdm(rows, desc="annotating"):
        image_path = Path(row["image_path"])
        full_path = root / image_path
        if not full_path.exists():
            continue
        image = cv2.imread(str(full_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        bbox, conf, status = detect_die_bbox(image)
        die_name = row.get("die_name")
        face_value = row.get("face_value")
        if die_name is None or face_value is None:
            die_name, face_value = parse_label_from_path(image_path)
        class_name = f"{die_name}_{int(face_value)}"
        out.append(
            {
                "image_path": normalize_path(image_path),
                "width": width,
                "height": height,
                "die_name": die_name,
                "face_value": int(face_value),
                "class_name": class_name,
                "class_id": class_to_id[class_name],
                "source_clip_id": row.get("source_clip_id", Path(image_path).stem.rsplit("_", 1)[0]),
                "die_instance_id": row.get("die_instance_id", f"{die_name}:{class_name}"),
                "frame_index": row.get("frame_index"),
                "bbox": bbox,
                "bbox_xywhn": [v / d for v, d in zip(xyxy_to_cxcywh(bbox), [width, height, width, height])],
                "bbox_status": row.get("bbox_status", status) if "bbox" in row else status,
                "bbox_confidence": conf,
            }
        )
    return out


def write_yolo_labels(rows: list[dict[str, Any]], output_dir: Path, split: str) -> None:
    labels_dir = ensure_dir(output_dir / "yolo" / "labels" / split)
    images_file = output_dir / "yolo" / f"{split}.txt"
    ensure_dir(images_file.parent)
    with open(images_file, "w", encoding="utf-8") as list_file:
        for row in rows:
            image_path = row["image_path"]
            label_path = labels_dir / (Path(image_path).stem + ".txt")
            values = [row["class_id"], *row["bbox_xywhn"]]
            label_path.write_text(" ".join(str(v) for v in values) + "\n", encoding="utf-8")
            list_file.write(image_path + "\n")


def write_dataset_yaml(output_dir: Path, class_names: list[str]) -> None:
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(class_names))
    text = (
        f"path: {normalize_path(output_dir / 'yolo')}\n"
        "train: train.txt\n"
        "val: valid.txt\n"
        f"names:\n{names}\n"
    )
    (output_dir / "yolo" / "dataset.yaml").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate automatic dice bounding boxes.")
    parser.add_argument("--root", default=".", help="Repository root.")
    parser.add_argument("--manifest-dir", default="dice/manifests/clip_holdout_v1")
    parser.add_argument("--output-dir", default="annotations/auto")
    parser.add_argument("--include-yolo", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    manifest_dir = root / args.manifest_dir
    output_dir = root / args.output_dir
    ensure_dir(output_dir)

    train_src = read_source_manifest(manifest_dir / "train_manifest.jsonl")
    valid_src = read_source_manifest(manifest_dir / "valid_manifest.jsonl")
    class_names = class_names_from_rows(train_src + valid_src)
    class_to_id = {name: i for i, name in enumerate(class_names)}

    train_rows = build_rows(train_src, root, class_to_id)
    valid_rows = build_rows(valid_src, root, class_to_id)

    write_jsonl(output_dir / "train_manifest.jsonl", train_rows)
    write_jsonl(output_dir / "valid_manifest.jsonl", valid_rows)
    (output_dir / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    if args.include_yolo:
        write_yolo_labels(train_rows, output_dir, "train")
        write_yolo_labels(valid_rows, output_dir, "valid")
        write_dataset_yaml(output_dir, class_names)

    print(f"Wrote {len(train_rows)} train and {len(valid_rows)} valid rows to {output_dir}")


if __name__ == "__main__":
    main()
