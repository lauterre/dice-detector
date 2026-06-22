from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

from .utils import read_jsonl, write_jsonl


DEFAULT_CSVS = [
    "data/combined/manifest.csv",
    "data/visual_batches_reviewed/manifest_with_visual_batches.csv",
    "data/bboxes/bboxes.csv",
    "data/bboxes/bboxes_reviewed.csv",
    "data/bboxes/manual_bbox_overrides.csv",
]

DEFAULT_JSONLS = [
    "data/combined/manifest.jsonl",
    "annotations/reviewed/train_manifest.jsonl",
    "annotations/reviewed/valid_manifest.jsonl",
    "annotations/reviewed/test_manifest.jsonl",
]


def resolve(path: str | Path) -> Path:
    return Path(path)


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def image_path_from_row(row: pd.Series) -> str | None:
    for col in ["combined_path", "image_path"]:
        if col in row and pd.notna(row[col]):
            return str(row[col])
    return None


def collect_image_sizes(csv_paths: list[Path], target_size: int) -> dict[str, tuple[Path, int, int]]:
    affected: dict[str, tuple[Path, int, int]] = {}
    for csv_path in csv_paths:
        df = read_table(csv_path)
        if df.empty or "image_id" not in df.columns:
            continue
        for _, row in df.iterrows():
            image_id = str(row["image_id"])
            if image_id in affected:
                continue
            image_path_value = image_path_from_row(row)
            if not image_path_value:
                continue
            image_path = Path(image_path_value)
            if not image_path.exists():
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            height, width = image.shape[:2]
            if (width, height) != (target_size, target_size):
                affected[image_id] = (image_path, width, height)
    return affected


def backup_and_resize_images(
    affected: dict[str, tuple[Path, int, int]],
    backup_dir: Path,
    target_size: int,
    dry_run: bool,
) -> None:
    backup_dir.mkdir(parents=True, exist_ok=True)
    for image_path, _, _ in affected.values():
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        backup_path = backup_dir / image_path.as_posix().replace(":", "").replace("/", "__").replace("\\", "__")
        if dry_run:
            continue
        if not backup_path.exists():
            shutil.copy2(image_path, backup_path)
        resized = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(image_path), resized)


def scale_bbox_columns(df: pd.DataFrame, affected: dict[str, tuple[Path, int, int]], target_size: int) -> pd.DataFrame:
    if df.empty or "image_id" not in df.columns:
        return df
    out = df.copy()
    bbox_cols = ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
    numeric_cols = [
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "bbox_cx_norm",
        "bbox_cy_norm",
        "bbox_w_norm",
        "bbox_h_norm",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    for idx, row in out.iterrows():
        image_id = str(row["image_id"])
        if image_id not in affected:
            continue
        _, old_w, old_h = affected[image_id]
        sx = target_size / old_w
        sy = target_size / old_h

        if all(col in out.columns for col in bbox_cols):
            out.at[idx, "bbox_x1"] = float(row["bbox_x1"]) * sx
            out.at[idx, "bbox_x2"] = float(row["bbox_x2"]) * sx
            out.at[idx, "bbox_y1"] = float(row["bbox_y1"]) * sy
            out.at[idx, "bbox_y2"] = float(row["bbox_y2"]) * sy

            x1 = float(out.at[idx, "bbox_x1"])
            y1 = float(out.at[idx, "bbox_y1"])
            x2 = float(out.at[idx, "bbox_x2"])
            y2 = float(out.at[idx, "bbox_y2"])
            if "bbox_cx_norm" in out.columns:
                out.at[idx, "bbox_cx_norm"] = ((x1 + x2) / 2.0) / target_size
            if "bbox_cy_norm" in out.columns:
                out.at[idx, "bbox_cy_norm"] = ((y1 + y2) / 2.0) / target_size
            if "bbox_w_norm" in out.columns:
                out.at[idx, "bbox_w_norm"] = (x2 - x1) / target_size
            if "bbox_h_norm" in out.columns:
                out.at[idx, "bbox_h_norm"] = (y2 - y1) / target_size

        for col in ["width", "output_width"]:
            if col in out.columns:
                out.at[idx, col] = target_size
        for col in ["height", "output_height"]:
            if col in out.columns:
                out.at[idx, col] = target_size
        if "was_non_square" in out.columns:
            out.at[idx, "was_non_square"] = False
    return out


def update_csvs(csv_paths: list[Path], affected: dict[str, tuple[Path, int, int]], target_size: int, dry_run: bool) -> None:
    for csv_path in csv_paths:
        df = read_table(csv_path)
        if df.empty or "image_id" not in df.columns:
            continue
        updated = scale_bbox_columns(df, affected, target_size)
        touched = updated["image_id"].astype(str).isin(affected).sum()
        if touched and not dry_run:
            updated.to_csv(csv_path, index=False)


def update_jsonl_row(row: dict[str, Any], affected: dict[str, tuple[Path, int, int]], target_size: int) -> dict[str, Any]:
    image_id = str(row.get("image_id", ""))
    if image_id not in affected:
        return row
    _, old_w, old_h = affected[image_id]
    sx = target_size / old_w
    sy = target_size / old_h
    out = dict(row)
    if "bbox" in out and len(out["bbox"]) == 4:
        x1, y1, x2, y2 = [float(v) for v in out["bbox"]]
        out["bbox"] = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
        out["bbox_xywhn"] = [
            ((out["bbox"][0] + out["bbox"][2]) / 2.0) / target_size,
            ((out["bbox"][1] + out["bbox"][3]) / 2.0) / target_size,
            (out["bbox"][2] - out["bbox"][0]) / target_size,
            (out["bbox"][3] - out["bbox"][1]) / target_size,
        ]
    out["width"] = target_size
    out["height"] = target_size
    return out


def update_jsonls(jsonl_paths: list[Path], affected: dict[str, tuple[Path, int, int]], target_size: int, dry_run: bool) -> None:
    for jsonl_path in jsonl_paths:
        if not jsonl_path.exists():
            continue
        rows = read_jsonl(jsonl_path)
        updated = [update_jsonl_row(row, affected, target_size) for row in rows]
        touched = sum(str(row.get("image_id", "")) in affected for row in rows)
        if touched and not dry_run:
            write_jsonl(jsonl_path, updated)


def write_summary(
    output_path: Path,
    affected: dict[str, tuple[Path, int, int]],
    target_size: int,
    dry_run: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "target_size": target_size,
        "dry_run": dry_run,
        "affected_count": len(affected),
        "affected": [
            {
                "image_id": image_id,
                "path": str(path),
                "old_width": width,
                "old_height": height,
                "new_width": target_size,
                "new_height": target_size,
            }
            for image_id, (path, width, height) in sorted(affected.items())
        ],
    }
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resize dataset images to a fixed square size and rescale bboxes.")
    parser.add_argument("--target-size", type=int, default=480)
    parser.add_argument("--backup-dir", default="data/backups/non_480_images")
    parser.add_argument("--summary", default="reports/image_size_standardization/summary.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--csv", action="append", default=[], help="Additional CSV path to update.")
    parser.add_argument("--jsonl", action="append", default=[], help="Additional JSONL path to update.")
    args = parser.parse_args()

    csv_paths = [resolve(path) for path in DEFAULT_CSVS + args.csv]
    jsonl_paths = [resolve(path) for path in DEFAULT_JSONLS + args.jsonl]
    affected = collect_image_sizes(csv_paths, args.target_size)
    backup_and_resize_images(affected, resolve(args.backup_dir), args.target_size, args.dry_run)
    update_csvs(csv_paths, affected, args.target_size, args.dry_run)
    update_jsonls(jsonl_paths, affected, args.target_size, args.dry_run)
    write_summary(resolve(args.summary), affected, args.target_size, args.dry_run)

    print(json.dumps({
        "target_size": args.target_size,
        "dry_run": args.dry_run,
        "affected_count": len(affected),
        "summary": args.summary,
        "backup_dir": args.backup_dir,
    }, indent=2))


if __name__ == "__main__":
    main()
