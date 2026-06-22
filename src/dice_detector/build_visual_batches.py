from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .utils import normalize_path


@dataclass
class Features:
    image_id: str
    class_name: str
    crop_dhash: str
    hue: float
    sat: float
    val: float


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {item: item for item in items}
        self.size = {item: 1 for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, a: str, b: str) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def dhash_array(image_rgb: np.ndarray, hash_size: int = 8) -> str:
    pil = Image.fromarray(image_rgb).convert("L")
    small = pil.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(small.getdata())
    bits = []
    row_width = hash_size + 1
    for y in range(hash_size):
        row = pixels[y * row_width:(y + 1) * row_width]
        for x in range(hash_size):
            bits.append(1 if row[x] > row[x + 1] else 0)
    value = 0
    for bit in bits:
        value = (value << 1) | bit
    return f"{value:016x}"


def row_box(row: dict[str, str]) -> tuple[int, int, int, int] | None:
    try:
        return (
            int(float(row["bbox_x1"])),
            int(float(row["bbox_y1"])),
            int(float(row["bbox_x2"])),
            int(float(row["bbox_y2"])),
        )
    except (KeyError, TypeError, ValueError):
        return None


def crop_with_margin(image_bgr: np.ndarray, box: tuple[int, int, int, int], margin: float = 0.08) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    mx = int(round(bw * margin))
    my = int(round(bh * margin))
    x1 = max(0, x1 - mx)
    y1 = max(0, y1 - my)
    x2 = min(w, x2 + mx)
    y2 = min(h, y2 + my)
    return image_bgr[y1:y2, x1:x2]


def extract_features(row: dict[str, str]) -> Features | None:
    image_path = Path(row["combined_path"])
    image = cv2.imread(str(image_path))
    box = row_box(row)
    if image is None or box is None:
        return None
    crop = crop_with_margin(image, box)
    if crop.size == 0:
        return None
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    crop_hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mean = crop_hsv.reshape(-1, 3).mean(axis=0)
    class_name = f"{row['die_name']}_{int(float(row['face_value']))}"
    return Features(
        image_id=row["image_id"],
        class_name=class_name,
        crop_dhash=dhash_array(crop_rgb),
        hue=float(mean[0]),
        sat=float(mean[1]),
        val=float(mean[2]),
    )


def color_distance(a: Features, b: Features) -> float:
    hue_delta = min(abs(a.hue - b.hue), 180 - abs(a.hue - b.hue)) / 90.0
    sat_delta = abs(a.sat - b.sat) / 255.0
    val_delta = abs(a.val - b.val) / 255.0
    return (hue_delta * hue_delta + sat_delta * sat_delta + val_delta * val_delta) ** 0.5


def build_pairs(
    features: list[Features],
    max_hamming: int,
    relaxed_hamming: int,
    max_color_distance: float,
    max_pairs_per_image: int,
) -> list[dict[str, object]]:
    by_class: dict[str, list[Features]] = defaultdict(list)
    for feat in features:
        by_class[feat.class_name].append(feat)

    pairs: list[dict[str, object]] = []
    per_image: Counter[str] = Counter()
    for class_name, items in sorted(by_class.items()):
        for i, left in enumerate(items):
            candidates: list[tuple[int, float, Features, str]] = []
            for right in items[i + 1:]:
                dist = hamming_hex(left.crop_dhash, right.crop_dhash)
                cdist = color_distance(left, right)
                reason = ""
                if dist <= max_hamming:
                    reason = "crop_dhash"
                elif dist <= relaxed_hamming and cdist <= max_color_distance:
                    reason = "crop_dhash_color"
                if reason:
                    candidates.append((dist, cdist, right, reason))
            candidates.sort(key=lambda item: (item[0], item[1]))
            for dist, cdist, right, reason in candidates:
                if per_image[left.image_id] >= max_pairs_per_image:
                    break
                if per_image[right.image_id] >= max_pairs_per_image:
                    continue
                pairs.append(
                    {
                        "left_image_id": left.image_id,
                        "right_image_id": right.image_id,
                        "class_name": class_name,
                        "hamming_distance": dist,
                        "color_distance": round(cdist, 4),
                        "match_reason": reason,
                    }
                )
                per_image[left.image_id] += 1
                per_image[right.image_id] += 1
    return pairs


def assign_batches(rows: list[dict[str, str]], pairs: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    ids = [row["image_id"] for row in rows]
    uf = UnionFind(ids)

    for row in rows:
        source = row.get("dataset_source", "")
        source_clip_id = row.get("source_clip_id", "")
        if source and source != "dados480" and source_clip_id:
            # Legacy video frames from the same clip should stay together.
            pass

    legacy_by_clip: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row.get("dataset_source") != "dados480":
            key = f"{row.get('die_name')}::{row.get('source_clip_id')}"
            legacy_by_clip[key].append(row["image_id"])
    for image_ids in legacy_by_clip.values():
        first = image_ids[0]
        for image_id in image_ids[1:]:
            uf.union(first, image_id)

    for pair in pairs:
        uf.union(str(pair["left_image_id"]), str(pair["right_image_id"]))

    by_id = {row["image_id"]: row for row in rows}
    components: dict[str, list[dict[str, str]]] = defaultdict(list)
    for image_id in ids:
        components[uf.find(image_id)].append(by_id[image_id])

    sorted_components = sorted(components.values(), key=lambda items: (-len(items), items[0]["image_id"]))
    image_to_batch: dict[str, str] = {}
    batch_rows: list[dict[str, object]] = []
    for idx, items in enumerate(sorted_components, start=1):
        batch_id = f"vb_{idx:05d}"
        for row in items:
            image_to_batch[row["image_id"]] = batch_id
        sources = Counter(row.get("dataset_source", "") for row in items)
        labels = Counter(f"{row.get('die_name')}_{int(float(row.get('face_value', 0)))}" for row in items)
        batch_rows.append(
            {
                "visual_batch_id": batch_id,
                "image_count": len(items),
                "dataset_sources": ";".join(f"{k}:{v}" for k, v in sorted(sources.items())),
                "class_names": ";".join(sorted(labels)),
                "dominant_class_name": labels.most_common(1)[0][0],
                "source_batch_ids": ";".join(sorted({row.get("source_batch_id", "") for row in items if row.get("source_batch_id", "")})),
                "image_ids": ";".join(sorted(row["image_id"] for row in items)),
            }
        )

    enriched: list[dict[str, object]] = []
    batch_size = {row["visual_batch_id"]: row["image_count"] for row in batch_rows}
    for row in rows:
        batch_id = image_to_batch[row["image_id"]]
        out = dict(row)
        out["visual_batch_id"] = batch_id
        out["visual_batch_size"] = batch_size[batch_id]
        out["split_group_id"] = batch_id
        enriched.append(out)
    return enriched, batch_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build visual batch ids from bbox crops and perceptual similarity.")
    parser.add_argument("--bboxes", default="data/bboxes/bboxes.csv")
    parser.add_argument("--output-dir", default="data/visual_batches")
    parser.add_argument("--max-hamming", type=int, default=4)
    parser.add_argument("--relaxed-hamming", type=int, default=8)
    parser.add_argument("--max-color-distance", type=float, default=0.20)
    parser.add_argument("--max-pairs-per-image", type=int, default=8)
    args = parser.parse_args()

    rows = read_csv(Path(args.bboxes))
    features = [feat for row in rows if (feat := extract_features(row)) is not None]
    pairs = build_pairs(
        features,
        max_hamming=args.max_hamming,
        relaxed_hamming=args.relaxed_hamming,
        max_color_distance=args.max_color_distance,
        max_pairs_per_image=args.max_pairs_per_image,
    )
    enriched, batches = assign_batches(rows, pairs)

    out = Path(args.output_dir)
    write_csv(out / "similar_pairs.csv", pairs)
    write_csv(out / "visual_batches.csv", batches)
    write_csv(out / "manifest_with_visual_batches.csv", enriched, fieldnames=list(enriched[0].keys()) if enriched else [])

    summary = {
        "input": normalize_path(args.bboxes),
        "images": len(rows),
        "features": len(features),
        "similar_pairs": len(pairs),
        "visual_batches": len(batches),
        "params": {
            "max_hamming": args.max_hamming,
            "relaxed_hamming": args.relaxed_hamming,
            "max_color_distance": args.max_color_distance,
            "max_pairs_per_image": args.max_pairs_per_image,
        },
        "outputs": ["similar_pairs.csv", "visual_batches.csv", "manifest_with_visual_batches.csv"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
