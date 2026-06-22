from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def quality_flags(row: dict[str, str]) -> tuple[list[str], dict[str, float]]:
    width = as_float(row, "width", 1.0)
    height = as_float(row, "height", 1.0)
    x1 = as_float(row, "bbox_x1")
    y1 = as_float(row, "bbox_y1")
    x2 = as_float(row, "bbox_x2")
    y2 = as_float(row, "bbox_y2")
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    area_ratio = (bw * bh) / max(width * height, 1.0)
    aspect = bw / max(bh, 1.0)
    cx_norm = ((x1 + x2) / 2.0) / max(width, 1.0)
    cy_norm = ((y1 + y2) / 2.0) / max(height, 1.0)
    center_offset = ((cx_norm - 0.5) ** 2 + (cy_norm - 0.5) ** 2) ** 0.5
    edge_margin = min(x1 / max(width, 1.0), y1 / max(height, 1.0), (width - x2) / max(width, 1.0), (height - y2) / max(height, 1.0))
    confidence = as_float(row, "bbox_confidence")
    status = row.get("bbox_status", "")

    flags: list[str] = []
    if status not in {"auto"}:
        flags.append(f"status_{status or 'missing'}")
    if confidence < 0.55:
        flags.append("low_confidence")
    if area_ratio < 0.035:
        flags.append("small_box")
    if area_ratio > 0.68:
        flags.append("large_box")
    if aspect < 0.35 or aspect > 2.4:
        flags.append("odd_aspect")
    if edge_margin < 0.005:
        flags.append("touches_edge")
    if center_offset > 0.42:
        flags.append("very_off_center")

    metrics = {
        "bbox_area_ratio": area_ratio,
        "bbox_aspect_ratio": aspect,
        "bbox_center_offset": center_offset,
        "bbox_edge_margin": edge_margin,
    }
    return flags, metrics


def draw_grid(rows: list[dict[str, object]], output_path: Path, max_images: int, seed: int) -> None:
    if not rows:
        return
    rng = random.Random(seed)
    sample = list(rows)
    rng.shuffle(sample)
    sample = sample[:max_images]
    thumb = 220
    cols = 4
    rows_count = int(np.ceil(len(sample) / cols))
    grid = np.full((rows_count * thumb, cols * thumb, 3), 245, dtype=np.uint8)

    for idx, row in enumerate(sample):
        image = cv2.imread(str(row["combined_path"]))
        if image is None:
            continue
        h, w = image.shape[:2]
        scale = min((thumb - 26) / max(w, 1), (thumb - 48) / max(h, 1))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        xoff = (thumb - new_w) // 2
        yoff = 18
        tile_r = idx // cols
        tile_c = idx % cols
        y0 = tile_r * thumb + yoff
        x0 = tile_c * thumb + xoff
        grid[y0:y0 + new_h, x0:x0 + new_w] = resized

        try:
            x1 = int(float(row["bbox_x1"]) * scale) + x0
            y1 = int(float(row["bbox_y1"]) * scale) + y0
            x2 = int(float(row["bbox_x2"]) * scale) + x0
            y2 = int(float(row["bbox_y2"]) * scale) + y0
            cv2.rectangle(grid, (x1, y1), (x2, y2), (0, 0, 255), 2)
        except (KeyError, TypeError, ValueError):
            pass

        label = f"{row.get('source_label', '')} {row.get('bbox_status', '')} {float(row.get('bbox_confidence', 0)):.2f}"
        flags = str(row.get("bbox_review_flags", ""))[:32]
        cv2.putText(grid, label, (tile_c * thumb + 6, tile_r * thumb + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(grid, flags, (tile_c * thumb + 6, tile_r * thumb + thumb - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (30, 30, 30), 1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize and sample questionable Dados_480 bounding boxes.")
    parser.add_argument("--bboxes", default="data/bboxes/bboxes.csv")
    parser.add_argument("--output-dir", default="reports/dados480_bbox_review")
    parser.add_argument("--max-grid-images", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [row for row in read_csv(Path(args.bboxes)) if row.get("dataset_source") == "dados480"]
    reviewed: list[dict[str, object]] = []
    doubtful: list[dict[str, object]] = []
    for row in rows:
        flags, metrics = quality_flags(row)
        out: dict[str, object] = dict(row)
        out.update({key: round(value, 6) for key, value in metrics.items()})
        out["bbox_review_flags"] = ";".join(flags)
        reviewed.append(out)
        if flags:
            doubtful.append(out)

    out_dir = Path(args.output_dir)
    write_csv(out_dir / "dados480_bbox_quality.csv", reviewed)
    write_csv(out_dir / "dados480_doubtful_bboxes.csv", doubtful)
    draw_grid(doubtful, out_dir / "doubtful_bboxes_grid.jpg", args.max_grid_images, args.seed)
    draw_grid(reviewed, out_dir / "random_bboxes_grid.jpg", args.max_grid_images, args.seed)

    flag_counts: Counter[str] = Counter()
    for row in doubtful:
        for flag in str(row["bbox_review_flags"]).split(";"):
            if flag:
                flag_counts[flag] += 1

    summary = {
        "input": args.bboxes,
        "dados480_total": len(rows),
        "doubtful_total": len(doubtful),
        "doubtful_fraction": round(len(doubtful) / max(len(rows), 1), 4),
        "bbox_status_counts": dict(Counter(row.get("bbox_status", "") for row in rows)),
        "review_flag_counts": dict(sorted(flag_counts.items())),
        "outputs": [
            "dados480_bbox_quality.csv",
            "dados480_doubtful_bboxes.csv",
            "doubtful_bboxes_grid.jpg",
            "random_bboxes_grid.jpg",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
