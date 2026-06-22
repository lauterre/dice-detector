from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2

from .annotations import detect_die_bbox
from .utils import xyxy_to_cxcywh


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def annotate_row(row: dict, image_column: str) -> dict:
    image_path = Path(row[image_column])
    image = cv2.imread(str(image_path))
    if image is None:
        out = dict(row)
        out.update(
            {
                "bbox_x1": "",
                "bbox_y1": "",
                "bbox_x2": "",
                "bbox_y2": "",
                "bbox_cx_norm": "",
                "bbox_cy_norm": "",
                "bbox_w_norm": "",
                "bbox_h_norm": "",
                "bbox_confidence": 0.0,
                "bbox_status": "read_error",
                "bbox_method": "opencv_heuristic_v1",
            }
        )
        return out

    height, width = image.shape[:2]
    bbox, confidence, status = detect_die_bbox(image)
    cx, cy, bw, bh = xyxy_to_cxcywh(bbox)
    out = dict(row)
    out.update(
        {
            "width": width,
            "height": height,
            "bbox_x1": int(bbox[0]),
            "bbox_y1": int(bbox[1]),
            "bbox_x2": int(bbox[2]),
            "bbox_y2": int(bbox[3]),
            "bbox_cx_norm": cx / width,
            "bbox_cy_norm": cy / height,
            "bbox_w_norm": bw / width,
            "bbox_h_norm": bh / height,
            "bbox_confidence": confidence,
            "bbox_status": status,
            "bbox_method": "opencv_heuristic_v1",
        }
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate bounding boxes for dice images using OpenCV heuristics.")
    parser.add_argument("--input", default="data/combined/manifest.csv", help="CSV manifest with image paths.")
    parser.add_argument("--output-dir", default="data/bboxes", help="Directory for bbox CSV/JSONL outputs.")
    parser.add_argument("--image-column", default="combined_path", help="Column containing image paths.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for quick tests.")
    parser.add_argument("--progress-every", type=int, default=500)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    rows = read_csv(input_path)
    if args.limit is not None:
        rows = rows[: args.limit]

    annotated: list[dict] = []
    total = len(rows)
    for idx, row in enumerate(rows, start=1):
        annotated.append(annotate_row(row, args.image_column))
        if args.progress_every and (idx % args.progress_every == 0 or idx == total):
            print(f"annotated={idx}/{total}")

    write_csv(output_dir / "bboxes.csv", annotated)
    write_jsonl(output_dir / "bboxes.jsonl", annotated)

    status_counts: dict[str, int] = {}
    for row in annotated:
        status = str(row["bbox_status"])
        status_counts[status] = status_counts.get(status, 0) + 1

    summary = {
        "input": str(input_path),
        "total": total,
        "status_counts": status_counts,
        "method": "opencv_heuristic_v1",
        "outputs": ["bboxes.csv", "bboxes.jsonl"],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
