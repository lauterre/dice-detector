from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EVAL_SPLITS = {"valid", "validation", "val", "test"}


def infer_split_from_manifest(path: str | Path) -> str | None:
    name = Path(path).stem.lower()
    for split in ("train", "valid", "validation", "val", "test"):
        if name == split or name.startswith(f"{split}_") or name.endswith(f"_{split}"):
            return split
    return None


def resize_pad_image_and_box(
    image_rgb: np.ndarray,
    bbox: list[float] | tuple[float, float, float, float],
    size: int,
    pad_value: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, list[float]]:
    h, w = image_rgb.shape[:2]
    scale = min(size / max(w, 1), size / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    out = np.full((size, size, 3), pad_value, dtype=np.uint8)
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    out[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    x1, y1, x2, y2 = [float(v) for v in bbox]
    mapped = [
        x1 * scale + pad_x,
        y1 * scale + pad_y,
        x2 * scale + pad_x,
        y2 * scale + pad_y,
    ]
    mapped[0::2] = [float(np.clip(v, 0, size)) for v in mapped[0::2]]
    mapped[1::2] = [float(np.clip(v, 0, size)) for v in mapped[1::2]]
    return out, mapped


def map_box_from_letterbox(
    box_xyxy: list[float] | tuple[float, float, float, float] | np.ndarray,
    original_width: int,
    original_height: int,
    size: int,
) -> list[int]:
    scale = min(size / max(original_width, 1), size / max(original_height, 1))
    new_w = max(1, int(round(original_width * scale)))
    new_h = max(1, int(round(original_height * scale)))
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    mapped = [
        (x1 - pad_x) / scale,
        (y1 - pad_y) / scale,
        (x2 - pad_x) / scale,
        (y2 - pad_y) / scale,
    ]
    mapped[0::2] = [float(np.clip(v, 0, original_width)) for v in mapped[0::2]]
    mapped[1::2] = [float(np.clip(v, 0, original_height)) for v in mapped[1::2]]
    return [int(round(v)) for v in mapped]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def list_texture_images(root: str | Path | None) -> list[Path]:
    if not root:
        return []
    root = Path(root)
    if not root.exists():
        return []
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]


def procedural_background(size: int, rng: random.Random, mode: str = "mixed") -> np.ndarray:
    if mode == "mixed":
        mode = rng.choice(["noise", "wood", "paper", "stripes", "gradient"])
    elif mode == "simple":
        mode = rng.choice(["solid", "gradient", "paper"])
    h = w = size
    if mode == "solid":
        base = np.array([rng.randint(80, 230) for _ in range(3)], dtype=np.uint8)
        bg = np.empty((h, w, 3), dtype=np.uint8)
        bg[:, :] = base
        if rng.random() < 0.35:
            noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, 3, (h, w, 1))
            bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return bg
    if mode == "noise":
        base = np.array([rng.randint(70, 220) for _ in range(3)], dtype=np.float32)
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, rng.uniform(15, 45), (h, w, 3))
        bg = np.clip(base + noise, 0, 255).astype(np.uint8)
        return cv2.GaussianBlur(bg, (0, 0), rng.uniform(2.0, 8.0))
    if mode == "wood":
        x = np.linspace(0, rng.uniform(8, 18), w, dtype=np.float32)
        y = np.linspace(0, rng.uniform(2, 8), h, dtype=np.float32)[:, None]
        grain = (np.sin(x + y + rng.random() * 10) + np.sin(x * 3.1 + rng.random() * 10) * 0.25)
        grain = (grain - grain.min()) / max(float(grain.max() - grain.min()), 1e-6)
        c1 = np.array([rng.randint(130, 190), rng.randint(90, 145), rng.randint(45, 95)], dtype=np.float32)
        c2 = np.array([rng.randint(190, 235), rng.randint(150, 190), rng.randint(90, 140)], dtype=np.float32)
        bg = c1 * (1 - grain[..., None]) + c2 * grain[..., None]
        return np.clip(bg, 0, 255).astype(np.uint8)
    if mode == "paper":
        base = rng.randint(180, 245)
        bg = np.full((h, w, 3), base, dtype=np.uint8)
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, 8, (h, w, 1))
        bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return cv2.GaussianBlur(bg, (3, 3), 0)
    if mode == "stripes":
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        c1 = np.array([rng.randint(80, 220) for _ in range(3)], dtype=np.uint8)
        c2 = np.array([rng.randint(80, 220) for _ in range(3)], dtype=np.uint8)
        stripe = rng.randint(18, 60)
        for x in range(w):
            bg[:, x] = c1 if (x // stripe) % 2 == 0 else c2
        return cv2.GaussianBlur(bg, (0, 0), rng.uniform(1.0, 4.0))
    xv = np.linspace(0, 1, w, dtype=np.float32)
    yv = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    mix = (xv + yv) / 2
    c1 = np.array([rng.randint(50, 210) for _ in range(3)], dtype=np.float32)
    c2 = np.array([rng.randint(80, 245) for _ in range(3)], dtype=np.float32)
    bg = c1 * (1 - mix[..., None]) + c2 * mix[..., None]
    return np.clip(bg, 0, 255).astype(np.uint8)


def load_texture_background(texture_paths: list[Path], size: int, rng: random.Random) -> np.ndarray | None:
    if not texture_paths:
        return None
    path = rng.choice(texture_paths)
    image = cv2.imread(str(path))
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    if h < 8 or w < 8:
        return None
    scale = max(size / h, size / w)
    new_w = max(size, int(round(w * scale)))
    new_h = max(size, int(round(h * scale)))
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    x = rng.randint(0, max(0, new_w - size))
    y = rng.randint(0, max(0, new_h - size))
    return image[y:y + size, x:x + size].copy()


def make_background(
    size: int,
    rng: random.Random,
    texture_paths: list[Path] | None = None,
    texture_prob: float = 0.85,
    background_mode: str = "mixed",
) -> tuple[np.ndarray, str]:
    texture_paths = texture_paths or []
    if background_mode == "texture" and not texture_paths:
        background_mode = "mixed"
    if background_mode in {"mixed", "texture"} and texture_paths and rng.random() < texture_prob:
        bg = load_texture_background(texture_paths, size, rng)
        if bg is not None:
            return bg, "texture"
    procedural_mode = "mixed" if background_mode == "texture" else background_mode
    return procedural_background(size, rng, mode=procedural_mode), f"procedural_{procedural_mode}"


def extract_die_crop(image_rgb: np.ndarray, bbox: list[int], margin: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    mx = int(round(bw * margin))
    my = int(round(bh * margin))
    x1 = max(0, x1 - mx)
    y1 = max(0, y1 - my)
    x2 = min(w, x2 + mx)
    y2 = min(h, y2 + my)
    crop = image_rgb[y1:y2, x1:x2].copy()
    mask = estimate_crop_mask(crop)
    return crop, mask


def estimate_crop_mask(crop_rgb: np.ndarray) -> np.ndarray:
    if crop_rgb.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    h, w = gray.shape[:2]
    masks: list[np.ndarray] = []
    grab = np.zeros((h, w), dtype=np.uint8)
    if h >= 12 and w >= 12:
        rect = (max(1, int(w * 0.08)), max(1, int(h * 0.08)), max(2, int(w * 0.84)), max(2, int(h * 0.84)))
        gc_mask = np.zeros((h, w), np.uint8)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(crop_bgr, gc_mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
            grab = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype("uint8")
            masks.append(grab)
        except cv2.error:
            pass
    _, dark = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, light = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, sat = cv2.threshold(hsv[:, :, 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.extend([dark, light, sat])

    combined = np.zeros((h, w), dtype=np.uint8)
    center = np.array([w / 2, h / 2], dtype=np.float32)
    best_score = -1.0
    best = None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for mask in masks:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 0.03 * h * w or area > 0.92 * h * w:
                continue
            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
            dist = np.linalg.norm(np.array([cx, cy]) - center) / max(h, w)
            score = area / max(h * w, 1) - 0.45 * dist
            if score > best_score:
                best_score = score
                best = contour
    if best is not None:
        cv2.drawContours(combined, [best], -1, 255, thickness=-1)
    else:
        combined[:, :] = 255
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(largest)
        combined[:, :] = 0
        cv2.drawContours(combined, [hull], -1, 255, thickness=-1)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    combined = cv2.dilate(combined, kernel, iterations=1)
    mask_area = float((combined > 0).mean())
    if mask_area < 0.12:
        combined[:, :] = 255
    combined = cv2.GaussianBlur(combined, (5, 5), 0)
    return combined


def transform_crop(
    crop_rgb: np.ndarray,
    mask: np.ndarray,
    rng: random.Random,
    scale_range: tuple[float, float] = (0.55, 1.35),
    rotate_range: tuple[float, float] = (-35, 35),
) -> tuple[np.ndarray, np.ndarray]:
    h, w = crop_rgb.shape[:2]
    if h < 2 or w < 2:
        return crop_rgb, mask
    scale = rng.uniform(*scale_range)
    angle = rng.uniform(*rotate_range)
    center = (w / 2, h / 2)
    mat = cv2.getRotationMatrix2D(center, angle, scale)
    cos = abs(mat[0, 0])
    sin = abs(mat[0, 1])
    new_w = int(round(h * sin + w * cos))
    new_h = int(round(h * cos + w * sin))
    mat[0, 2] += new_w / 2 - center[0]
    mat[1, 2] += new_h / 2 - center[1]
    crop_t = cv2.warpAffine(crop_rgb, mat, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    mask_t = cv2.warpAffine(mask, mat, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if rng.random() < 0.35:
        src = np.float32([[0, 0], [new_w - 1, 0], [new_w - 1, new_h - 1], [0, new_h - 1]])
        jitter = min(new_w, new_h) * rng.uniform(0.02, 0.08)
        dst = src + np.float32([[rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)] for _ in range(4)])
        persp = cv2.getPerspectiveTransform(src, dst)
        crop_t = cv2.warpPerspective(crop_t, persp, (new_w, new_h), borderMode=cv2.BORDER_REFLECT101)
        mask_t = cv2.warpPerspective(mask_t, persp, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return crop_t, mask_t


def paste_with_shadow(
    background: np.ndarray,
    crop_rgb: np.ndarray,
    mask: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, list[int]]:
    size = background.shape[0]
    h, w = crop_rgb.shape[:2]
    max_scale = min((size * 0.92) / max(w, 1), (size * 0.92) / max(h, 1), 1.0)
    if max_scale < 1.0:
        w2 = max(2, int(round(w * max_scale)))
        h2 = max(2, int(round(h * max_scale)))
        crop_rgb = cv2.resize(crop_rgb, (w2, h2), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (w2, h2), interpolation=cv2.INTER_AREA)
        h, w = crop_rgb.shape[:2]
    x = rng.randint(0, max(0, size - w))
    y = rng.randint(0, max(0, size - h))

    out = background.copy().astype(np.float32)
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    alpha = np.clip(alpha, 0, 1)

    shadow = cv2.GaussianBlur(mask, (0, 0), rng.uniform(4, 12)).astype(np.float32) / 255.0
    sx = int(rng.uniform(-0.04, 0.06) * size)
    sy = int(rng.uniform(0.02, 0.08) * size)
    shadow_layer = np.zeros((size, size), dtype=np.float32)
    x1s = max(0, x + sx)
    y1s = max(0, y + sy)
    x2s = min(size, x + sx + w)
    y2s = min(size, y + sy + h)
    src_x1 = max(0, -(x + sx))
    src_y1 = max(0, -(y + sy))
    if x2s > x1s and y2s > y1s:
        shadow_layer[y1s:y2s, x1s:x2s] = shadow[src_y1:src_y1 + y2s - y1s, src_x1:src_x1 + x2s - x1s]
        out *= (1.0 - shadow_layer[..., None] * rng.uniform(0.15, 0.35))

    roi = out[y:y + h, x:x + w]
    color_gain = np.array([rng.uniform(0.88, 1.12), rng.uniform(0.88, 1.12), rng.uniform(0.88, 1.12)], dtype=np.float32)
    crop_float = np.clip(crop_rgb.astype(np.float32) * color_gain + rng.uniform(-10, 10), 0, 255)
    out[y:y + h, x:x + w] = crop_float * alpha + roi * (1.0 - alpha)

    ys, xs = np.where(mask > 32)
    if len(xs) == 0 or len(ys) == 0:
        bbox = [x, y, x + w, y + h]
    else:
        bbox = [x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1]
    return np.clip(out, 0, 255).astype(np.uint8), bbox


def apply_global_noise(image_rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    out = image_rgb.copy()
    if rng.random() < 0.65:
        alpha = rng.uniform(0.82, 1.20)
        beta = rng.uniform(-22, 22)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.30:
        out = cv2.GaussianBlur(out, (rng.choice([3, 5]), rng.choice([3, 5])), 0)
    if rng.random() < 0.35:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, rng.uniform(3, 12), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(55, 92)]
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), encode_param)
        if ok:
            out = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out


def augment_detection_sample(
    row: dict[str, Any],
    output_size: int = 480,
    texture_paths: list[Path] | None = None,
    texture_prob: float = 0.85,
    background_mode: str = "mixed",
    seed: int | None = None,
) -> tuple[np.ndarray, list[int], dict[str, Any]]:
    rng = random.Random(seed)
    image_path = Path(row["image_path"])
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(image_path)
    actual_size = (image_bgr.shape[1], image_bgr.shape[0])
    if "width" in row and "height" in row and actual_size != (row["width"], row["height"]):
        raise ValueError(f"Image/annotation size mismatch for {image_path}: {actual_size}; synchronize the manifest")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    crop, mask = extract_die_crop(image_rgb, [int(v) for v in row["bbox"]])
    crop_t, mask_t = transform_crop(crop, mask, rng)
    background, background_source = make_background(
        output_size,
        rng,
        texture_paths,
        texture_prob=texture_prob,
        background_mode=background_mode,
    )
    aug, bbox = paste_with_shadow(background, crop_t, mask_t, rng)
    aug = apply_global_noise(aug, rng)
    meta = {
        "background_source": background_source,
        "class_name": row.get("class_name"),
        "source_image_path": str(image_path),
    }
    return aug, bbox, meta


def draw_bbox(image_rgb: np.ndarray, bbox: list[int], label: str | None = None) -> np.ndarray:
    out = image_rgb.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 210, 0), 2)
    if label:
        cv2.putText(out, label, (max(0, x1), max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 210, 0), 1, cv2.LINE_AA)
    return out


def make_grid(images: list[np.ndarray], cols: int = 4, tile: int = 260) -> np.ndarray:
    if not images:
        return np.zeros((tile, tile, 3), dtype=np.uint8)
    rows = int(np.ceil(len(images) / cols))
    grid = np.full((rows * tile, cols * tile, 3), 245, dtype=np.uint8)
    for idx, image in enumerate(images):
        h, w = image.shape[:2]
        scale = min((tile - 8) / max(w, 1), (tile - 8) / max(h, 1))
        resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        rh, rw = resized.shape[:2]
        r = idx // cols
        c = idx % cols
        y = r * tile + (tile - rh) // 2
        x = c * tile + (tile - rw) // 2
        grid[y:y + rh, x:x + rw] = resized
    return grid


def command_samples(args: argparse.Namespace) -> None:
    split = args.split or infer_split_from_manifest(args.manifest)
    if split in EVAL_SPLITS and not args.allow_eval_split:
        raise SystemExit(
            "DTD/compositing augmentation samples are train-only. "
            "Use --manifest with train data, or pass --allow-eval-split for a manual diagnostic outside evaluation."
        )
    rows = read_jsonl(Path(args.manifest))
    rng = random.Random(args.seed)
    texture_paths = list_texture_images(args.textures_dir)
    filtered = []
    for row in rows:
        x1, y1, x2, y2 = [float(v) for v in row["bbox"]]
        area = ((x2 - x1) * (y2 - y1)) / max(float(row["width"]) * float(row["height"]), 1.0)
        if args.min_area_ratio <= area <= args.max_area_ratio:
            filtered.append(row)
    if filtered:
        rows = filtered
    sample_rows = rng.sample(rows, min(args.count, len(rows)))
    drawn: list[np.ndarray] = []
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = []
    for idx, row in enumerate(sample_rows, start=1):
        image, bbox, meta = augment_detection_sample(
            row,
            output_size=args.output_size,
            texture_paths=texture_paths,
            texture_prob=args.texture_prob,
            background_mode=args.background_mode,
            seed=args.seed + idx,
        )
        label = str(row.get("class_name", ""))
        drawn_img = draw_bbox(image, bbox, label)
        drawn.append(drawn_img)
        filename = f"aug_sample_{idx:03d}_{label}.jpg"
        cv2.imwrite(str(out_dir / filename), cv2.cvtColor(drawn_img, cv2.COLOR_RGB2BGR))
        meta.update({"output_file": filename, "bbox": bbox})
        metadata.append(meta)
    grid = make_grid(drawn, cols=args.cols, tile=args.tile)
    cv2.imwrite(str(out_dir / "augmentation_samples_grid.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"samples": len(drawn), "textures_found": len(texture_paths), "output_dir": str(out_dir)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Dice compositing and background augmentation utilities.")
    sub = parser.add_subparsers(dest="command", required=True)

    samples = sub.add_parser("samples", help="Generate visual augmentation samples.")
    samples.add_argument("--manifest", default="annotations/reviewed/train_manifest.jsonl")
    samples.add_argument("--textures-dir", default="data/dtd/images")
    samples.add_argument("--output-dir", default="reports/augmentation_samples")
    samples.add_argument("--count", type=int, default=16)
    samples.add_argument("--output-size", type=int, default=480)
    samples.add_argument("--seed", type=int, default=42)
    samples.add_argument("--cols", type=int, default=4)
    samples.add_argument("--tile", type=int, default=280)
    samples.add_argument("--min-area-ratio", type=float, default=0.025)
    samples.add_argument("--max-area-ratio", type=float, default=0.28)
    samples.add_argument("--texture-prob", type=float, default=1.0)
    samples.add_argument(
        "--background-mode",
        choices=["mixed", "simple", "solid", "gradient", "paper", "noise", "wood", "stripes", "texture"],
        default="mixed",
    )
    samples.add_argument("--split", choices=["train", "valid", "validation", "val", "test"], default=None)
    samples.add_argument("--allow-eval-split", action="store_true")
    samples.set_defaults(func=command_samples)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
