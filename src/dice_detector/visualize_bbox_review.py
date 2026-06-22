from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def int_box(row: pd.Series, suffix: str = "") -> tuple[int, int, int, int]:
    if suffix:
        suffix = f"_{suffix}"
    return (
        int(float(row[f"bbox_x1{suffix}"])),
        int(float(row[f"bbox_y1{suffix}"])),
        int(float(row[f"bbox_x2{suffix}"])),
        int(float(row[f"bbox_y2{suffix}"])),
    )


def clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2


def draw_label(image: np.ndarray, text: str, xy: tuple[int, int], scale: float = 0.38) -> None:
    x, y = xy
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 1, cv2.LINE_AA)


def make_grid(rows: pd.DataFrame, output_path: Path, tile_size: int, cols: int) -> None:
    if rows.empty:
        return
    n = len(rows)
    rows_count = int(np.ceil(n / cols))
    grid = np.full((rows_count * tile_size, cols * tile_size, 3), 238, dtype=np.uint8)

    for idx, row in rows.reset_index(drop=True).iterrows():
        image = cv2.imread(str(row["combined_path"]))
        if image is None:
            continue
        h, w = image.shape[:2]
        pad_top = 34
        pad_bottom = 34
        scale = min((tile_size - 10) / max(w, 1), (tile_size - pad_top - pad_bottom) / max(h, 1))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

        tile_r = idx // cols
        tile_c = idx % cols
        base_y = tile_r * tile_size
        base_x = tile_c * tile_size
        xoff = base_x + (tile_size - new_w) // 2
        yoff = base_y + pad_top
        grid[yoff:yoff + new_h, xoff:xoff + new_w] = resized

        auto_box = clamp_box(int_box(row, "auto"), w, h)
        reviewed_box = clamp_box(int_box(row, "reviewed"), w, h)
        auto_scaled = tuple(int(round(v * scale)) for v in auto_box)
        reviewed_scaled = tuple(int(round(v * scale)) for v in reviewed_box)
        ax1, ay1, ax2, ay2 = auto_scaled
        rx1, ry1, rx2, ry2 = reviewed_scaled
        cv2.rectangle(grid, (xoff + ax1, yoff + ay1), (xoff + ax2, yoff + ay2), (0, 0, 255), 1)
        cv2.rectangle(grid, (xoff + rx1, yoff + ry1), (xoff + rx2, yoff + ry2), (0, 190, 0), 2)

        title = f"{row['image_id']} {row.get('source_label', '')} {row.get('manual_review_status', '')}"
        status = f"{row.get('original_bbox_status', '')} conf={float(row.get('original_bbox_confidence', 0)):.2f}"
        draw_label(grid, title[:42], (base_x + 6, base_y + 15), 0.34)
        draw_label(grid, status[:42], (base_x + 6, base_y + tile_size - 10), 0.32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid)


def bbox_metrics(row: pd.Series) -> dict[str, float | bool]:
    width = float(row["width"])
    height = float(row["height"])
    x1, y1, x2, y2 = int_box(row, "reviewed")
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    area_ratio = (bw * bh) / max(width * height, 1.0)
    aspect = bw / max(bh, 1.0)
    edge_margin = min(x1 / width, y1 / height, (width - x2) / width, (height - y2) / height)
    in_bounds = x1 >= 0 and y1 >= 0 and x2 <= width and y2 <= height and x2 > x1 and y2 > y1
    return {
        "reviewed_area_ratio": area_ratio,
        "reviewed_aspect_ratio": aspect,
        "reviewed_edge_margin": edge_margin,
        "reviewed_in_bounds": bool(in_bounds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create visual grids for manual bbox review.")
    parser.add_argument("--auto-bboxes", default="data/bboxes/bboxes.csv")
    parser.add_argument("--reviewed-bboxes", default="data/bboxes/bboxes_reviewed.csv")
    parser.add_argument("--overrides", default="data/bboxes/manual_bbox_overrides.csv")
    parser.add_argument("--output-dir", default="reports/manual_bbox_review")
    parser.add_argument("--tile-size", type=int, default=240)
    parser.add_argument("--cols", type=int, default=5)
    args = parser.parse_args()

    auto = read_csv(Path(args.auto_bboxes))
    reviewed = read_csv(Path(args.reviewed_bboxes))
    overrides = read_csv(Path(args.overrides))
    if auto.empty or reviewed.empty or overrides.empty:
        raise SystemExit("Missing auto, reviewed, or overrides CSV.")

    override_ids = set(overrides["image_id"].astype(str))
    auto_subset = auto[auto["image_id"].astype(str).isin(override_ids)].copy()
    reviewed_subset = reviewed[reviewed["image_id"].astype(str).isin(override_ids)].copy()
    merged = reviewed_subset.merge(
        auto_subset[["image_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]],
        on="image_id",
        how="left",
        suffixes=("_reviewed", "_auto"),
    )
    merged = merged.merge(
        overrides[["image_id", "manual_review_status", "original_bbox_status", "original_bbox_confidence"]],
        on="image_id",
        how="left",
        suffixes=("", "_override"),
    )
    if "manual_review_status_override" in merged.columns:
        merged["manual_review_status"] = merged["manual_review_status_override"].fillna(merged["manual_review_status"])
    if "original_bbox_status" not in merged.columns:
        merged["original_bbox_status"] = ""
    if "original_bbox_confidence" not in merged.columns:
        merged["original_bbox_confidence"] = 0.0

    metrics = pd.DataFrame([bbox_metrics(row) for _, row in merged.iterrows()])
    merged = pd.concat([merged.reset_index(drop=True), metrics], axis=1)
    merged["box_changed"] = (
        (merged["bbox_x1_auto"].astype(float) != merged["bbox_x1_reviewed"].astype(float))
        | (merged["bbox_y1_auto"].astype(float) != merged["bbox_y1_reviewed"].astype(float))
        | (merged["bbox_x2_auto"].astype(float) != merged["bbox_x2_reviewed"].astype(float))
        | (merged["bbox_y2_auto"].astype(float) != merged["bbox_y2_reviewed"].astype(float))
    )

    out = Path(args.output_dir)
    make_grid(merged, out / "manual_overrides_comparison_grid.jpg", args.tile_size, args.cols)
    merged.to_csv(out / "manual_overrides_review_table.csv", index=False)

    suspicious = merged[
        (~merged["reviewed_in_bounds"])
        | (merged["reviewed_area_ratio"] < 0.01)
        | (merged["reviewed_area_ratio"] > 0.80)
        | (merged["reviewed_aspect_ratio"] < 0.25)
        | (merged["reviewed_aspect_ratio"] > 3.0)
    ]
    make_grid(suspicious, out / "manual_overrides_suspicious_grid.jpg", args.tile_size, args.cols)
    suspicious.to_csv(out / "manual_overrides_suspicious.csv", index=False)

    summary = {
        "manual_overrides": int(len(merged)),
        "box_changed": int(merged["box_changed"].sum()),
        "review_status_counts": merged["manual_review_status"].fillna("").value_counts().to_dict(),
        "original_status_counts": merged["original_bbox_status"].fillna("").value_counts().to_dict(),
        "reviewed_in_bounds": int(merged["reviewed_in_bounds"].sum()),
        "suspicious_after_review": int(len(suspicious)),
        "outputs": [
            "manual_overrides_comparison_grid.jpg",
            "manual_overrides_review_table.csv",
            "manual_overrides_suspicious_grid.jpg",
            "manual_overrides_suspicious.csv",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
