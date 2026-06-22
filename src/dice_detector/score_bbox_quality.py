from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .annotations import candidate_masks, contour_boxes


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
        value = row.get(key, default)
        if value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2


def row_box(row: dict[str, str]) -> tuple[int, int, int, int]:
    return (
        int(round(as_float(row, "bbox_x1"))),
        int(round(as_float(row, "bbox_y1"))),
        int(round(as_float(row, "bbox_x2"))),
        int(round(as_float(row, "bbox_y2"))),
    )


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / max(area_a + area_b - inter, 1)


def center_inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = inner
    ox1, oy1, ox2, oy2 = outer
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    return ox1 <= cx <= ox2 and oy1 <= cy <= oy2


def edge_density(gray: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = box
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    edges = cv2.Canny(crop, 70, 160)
    return float((edges > 0).mean())


def crop_contrast(gray: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = box
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    return float(crop.std() / 255.0)


def best_inner_candidate(image_bgr: np.ndarray, current_box: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int] | None, float]:
    h, w = image_bgr.shape[:2]
    image_area = float(w * h)
    current_area = max(1, (current_box[2] - current_box[0]) * (current_box[3] - current_box[1]))
    best_box: tuple[int, int, int, int] | None = None
    best_score = -1.0

    for mask in candidate_masks(image_bgr):
        for x1, y1, x2, y2, contour_area in contour_boxes(mask):
            candidate = clamp_box((x1, y1, x2, y2), w, h)
            bw = candidate[2] - candidate[0]
            bh = candidate[3] - candidate[1]
            candidate_area = bw * bh
            if candidate_area <= 0:
                continue
            area_ratio = candidate_area / image_area
            if area_ratio < 0.01 or area_ratio > 0.65:
                continue
            aspect = bw / max(bh, 1)
            if aspect < 0.25 or aspect > 3.2:
                continue
            overlap = iou(candidate, current_box)
            if overlap < 0.03 and not center_inside(candidate, current_box):
                continue
            size_gain = current_area / max(candidate_area, 1)
            if size_gain < 1.25:
                continue
            fill = contour_area / max(candidate_area, 1)
            score = min(size_gain / 6.0, 1.0) * 0.55 + min(fill, 1.0) * 0.30 + min(overlap * 3.0, 1.0) * 0.15
            if score > best_score:
                best_score = score
                best_box = candidate
    return best_box, max(best_score, 0.0)


def score_row(row: dict[str, str]) -> dict[str, object]:
    image_path = Path(row["combined_path"])
    image = cv2.imread(str(image_path))
    width = int(round(as_float(row, "width", 1)))
    height = int(round(as_float(row, "height", 1)))
    box = clamp_box(row_box(row), width, height)
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    image_area = max(1.0, float(width * height))
    box_area = float(bw * bh)
    area_ratio = box_area / image_area
    aspect = bw / max(bh, 1)
    cx = ((x1 + x2) / 2) / max(width, 1)
    cy = ((y1 + y2) / 2) / max(height, 1)
    center_offset = ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5
    edge_margin = min(x1 / max(width, 1), y1 / max(height, 1), (width - x2) / max(width, 1), (height - y2) / max(height, 1))
    status = row.get("bbox_status", "")
    confidence = as_float(row, "bbox_confidence")
    bbox_source = row.get("bbox_source", "auto")

    flags: list[str] = []
    risk = 0.0
    if status in {"low_confidence", "auto_grabcut", "read_error"}:
        flags.append(f"status_{status}")
        risk += 26
    if confidence < 0.60:
        flags.append("very_low_confidence")
        risk += 22
    elif confidence < 0.85:
        flags.append("low_confidence")
        risk += 10

    if area_ratio > 0.65:
        flags.append("very_large_box")
        risk += 30
    elif area_ratio > 0.42:
        flags.append("large_box")
        risk += 20
    elif area_ratio > 0.32:
        flags.append("moderately_large_box")
        risk += 8
    if area_ratio < 0.018:
        flags.append("very_small_box")
        risk += 18
    elif area_ratio < 0.035:
        flags.append("small_box")
        risk += 8

    if aspect < 0.35 or aspect > 2.6:
        flags.append("odd_aspect")
        risk += 16
    if max(bw / max(width, 1), bh / max(height, 1)) > 0.78:
        flags.append("dominates_axis")
        risk += 14
    if edge_margin <= 0.002:
        flags.append("touches_edge")
        risk += 12
    elif edge_margin < 0.025:
        flags.append("near_edge")
        risk += 6
    if center_offset > 0.46:
        flags.append("very_off_center")
        risk += 12

    alt_box = None
    alt_score = 0.0
    alt_area_ratio = 0.0
    alt_iou = 0.0
    density = 0.0
    contrast = 0.0
    if image is None:
        flags.append("read_error")
        risk += 50
    else:
        img_h, img_w = image.shape[:2]
        if img_w != width or img_h != height:
            width, height = img_w, img_h
            box = clamp_box(box, width, height)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        density = edge_density(gray, box)
        contrast = crop_contrast(gray, box)
        alt_box, alt_score = best_inner_candidate(image, box)
        if alt_box is not None:
            alt_area = max(1, (alt_box[2] - alt_box[0]) * (alt_box[3] - alt_box[1]))
            alt_area_ratio = alt_area / max(box_area, 1)
            alt_iou = iou(alt_box, box)
            if alt_area_ratio < 0.45 and alt_score > 0.42:
                flags.append("loose_box_candidate")
                risk += 24
            elif alt_area_ratio < 0.65 and alt_score > 0.35:
                flags.append("possible_loose_box")
                risk += 10
        if density < 0.015 and contrast < 0.09:
            flags.append("low_internal_texture")
            risk += 8

    if bbox_source == "manual":
        flags.append("already_manual")
        risk = max(0.0, risk - 40)

    review_priority = "low"
    if risk >= 50:
        review_priority = "high"
    elif risk >= 30:
        review_priority = "medium"

    out = dict(row)
    out.update(
        {
            "qa_risk_score": round(min(risk, 100.0), 3),
            "qa_priority": review_priority,
            "qa_flags": ";".join(flags),
            "qa_bbox_area_ratio": round(area_ratio, 6),
            "qa_bbox_aspect_ratio": round(aspect, 6),
            "qa_bbox_center_offset": round(center_offset, 6),
            "qa_bbox_edge_margin": round(edge_margin, 6),
            "qa_edge_density": round(density, 6),
            "qa_contrast": round(contrast, 6),
            "qa_alt_box_x1": "" if alt_box is None else alt_box[0],
            "qa_alt_box_y1": "" if alt_box is None else alt_box[1],
            "qa_alt_box_x2": "" if alt_box is None else alt_box[2],
            "qa_alt_box_y2": "" if alt_box is None else alt_box[3],
            "qa_alt_score": round(alt_score, 6),
            "qa_alt_area_ratio_vs_current": round(alt_area_ratio, 6),
            "qa_alt_iou": round(alt_iou, 6),
        }
    )
    return out


def draw_grid(rows: list[dict[str, object]], output_path: Path, max_images: int, cols: int = 5, tile: int = 240) -> None:
    if not rows:
        return
    sample = rows[:max_images]
    rows_count = int(np.ceil(len(sample) / cols))
    grid = np.full((rows_count * tile, cols * tile, 3), 238, dtype=np.uint8)

    for idx, row in enumerate(sample):
        image = cv2.imread(str(row["combined_path"]))
        if image is None:
            continue
        h, w = image.shape[:2]
        top = 34
        bottom = 36
        scale = min((tile - 10) / max(w, 1), (tile - top - bottom) / max(h, 1))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        tr = idx // cols
        tc = idx % cols
        base_x = tc * tile
        base_y = tr * tile
        xoff = base_x + (tile - new_w) // 2
        yoff = base_y + top
        grid[yoff:yoff + new_h, xoff:xoff + new_w] = resized

        x1, y1, x2, y2 = row_box({k: str(v) for k, v in row.items()})
        box = tuple(int(round(v * scale)) for v in (x1, y1, x2, y2))
        cv2.rectangle(grid, (xoff + box[0], yoff + box[1]), (xoff + box[2], yoff + box[3]), (0, 190, 0), 2)

        if row.get("qa_alt_box_x1", "") != "":
            alt = (
                int(float(row["qa_alt_box_x1"])),
                int(float(row["qa_alt_box_y1"])),
                int(float(row["qa_alt_box_x2"])),
                int(float(row["qa_alt_box_y2"])),
            )
            alt_scaled = tuple(int(round(v * scale)) for v in alt)
            cv2.rectangle(
                grid,
                (xoff + alt_scaled[0], yoff + alt_scaled[1]),
                (xoff + alt_scaled[2], yoff + alt_scaled[3]),
                (255, 0, 0),
                1,
            )

        title = f"{row.get('image_id', '')} {row.get('source_label', '')} risk={row.get('qa_risk_score', '')}"
        flags = str(row.get("qa_flags", ""))[:45]
        cv2.putText(grid, title[:45], (base_x + 6, base_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(grid, flags, (base_x + 6, base_y + tile - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (30, 30, 30), 1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank bounding boxes by manual-review risk.")
    parser.add_argument("--bboxes", default="data/bboxes/bboxes_reviewed.csv")
    parser.add_argument("--output-dir", default="reports/global_bbox_qa")
    parser.add_argument("--candidate-threshold", type=float, default=30.0)
    parser.add_argument("--candidate-limit", type=int, default=800)
    parser.add_argument("--include-manual", action="store_true")
    parser.add_argument("--grid-images", type=int, default=80)
    parser.add_argument("--progress-every", type=int, default=1000)
    args = parser.parse_args()

    rows = read_csv(Path(args.bboxes))
    scored: list[dict[str, object]] = []
    total = len(rows)
    for idx, row in enumerate(rows, start=1):
        scored.append(score_row(row))
        if args.progress_every and (idx % args.progress_every == 0 or idx == total):
            print(f"scored={idx}/{total}")

    scored.sort(key=lambda row: float(row["qa_risk_score"]), reverse=True)
    candidates = [
        row for row in scored
        if float(row["qa_risk_score"]) >= args.candidate_threshold
        and (args.include_manual or row.get("bbox_source", "auto") != "manual")
    ]
    top_candidates = candidates[: args.candidate_limit]

    out = Path(args.output_dir)
    write_csv(out / "bbox_quality_all.csv", scored)
    write_csv(out / "bbox_review_candidates.csv", candidates)
    write_csv(out / f"bbox_review_candidates_top{args.candidate_limit}.csv", top_candidates)
    (out / f"review_ids_top{args.candidate_limit}.txt").write_text(
        "\n".join(str(row["image_id"]) for row in top_candidates) + ("\n" if top_candidates else ""),
        encoding="utf-8",
    )
    draw_grid(top_candidates, out / f"bbox_review_candidates_top{args.grid_images}_grid.jpg", args.grid_images)

    priority_counts = Counter(str(row["qa_priority"]) for row in scored)
    flag_counts: Counter[str] = Counter()
    for row in scored:
        for flag in str(row["qa_flags"]).split(";"):
            if flag:
                flag_counts[flag] += 1

    summary = {
        "input": args.bboxes,
        "total": len(scored),
        "candidate_threshold": args.candidate_threshold,
        "candidate_limit": args.candidate_limit,
        "candidate_count": len(candidates),
        "top_candidate_count": len(top_candidates),
        "manual_rows": sum(1 for row in scored if row.get("bbox_source") == "manual"),
        "priority_counts": dict(priority_counts),
        "top_flag_counts": dict(flag_counts.most_common(20)),
        "outputs": [
            "bbox_quality_all.csv",
            "bbox_review_candidates.csv",
            f"bbox_review_candidates_top{args.candidate_limit}.csv",
            f"review_ids_top{args.candidate_limit}.txt",
            f"bbox_review_candidates_top{args.grid_images}_grid.jpg",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
