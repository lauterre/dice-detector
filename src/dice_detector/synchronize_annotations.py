"""Synchronize annotation coordinates after an already recorded image resize.

Dry-run by default. Only records whose stored dimensions equal the recorded
pre-resize dimensions are scaled. Already synchronized records are untouched.
Every changed file is backed up before replacement; image pixels and split
assignments are never changed by this command.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
from pathlib import Path

from PIL import Image

from .standardize_images import DEFAULT_CSVS, DEFAULT_JSONLS


def synchronize_row(row: dict, resize: dict, bbox_in_current_pixels: bool = False) -> tuple[dict, bool]:
    old_size = (int(resize["old_width"]), int(resize["old_height"]))
    new_size = (int(resize["new_width"]), int(resize["new_height"]))
    if not row.get("width") or not row.get("height"):
        raise ValueError(f"Cannot infer coordinate space for {row.get('image_id')}; manual review required")
    stored_size = (int(float(row["width"])), int(float(row["height"])))
    if stored_size == new_size:
        return row, False
    if stored_size != old_size:
        raise ValueError(f"Unexpected coordinate space for {row.get('image_id')}: {stored_size}")
    result = dict(row)
    sx, sy = new_size[0] / old_size[0], new_size[1] / old_size[1]
    if bbox_in_current_pixels:
        sx = sy = 1.0
    box = None
    if "bbox" in row:
        box = [float(v) * s for v, s in zip(row["bbox"], (sx, sy, sx, sy))]
        result["bbox"] = box
    elif all(k in row for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")):
        box = [float(row[k]) * s for k, s in zip(
            ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"), (sx, sy, sx, sy))]
        result.update(zip(("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"), box))
    if box is not None:
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= new_size[0] and 0 <= y1 < y2 <= new_size[1]):
            raise ValueError(f"Invalid scaled bbox for {row.get('image_id')}: {box}")
        norm = [(x1 + x2) / (2 * new_size[0]), (y1 + y2) / (2 * new_size[1]),
                (x2 - x1) / new_size[0], (y2 - y1) / new_size[1]]
        if "bbox_xywhn" in row:
            result["bbox_xywhn"] = norm
        for key, value in zip(("bbox_cx_norm", "bbox_cy_norm", "bbox_w_norm", "bbox_h_norm"), norm):
            if key in row:
                result[key] = value
    result.update(width=new_size[0], height=new_size[1])
    for key, value in (("output_width", new_size[0]), ("output_height", new_size[1])):
        if key in row:
            result[key] = value
    return result, True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resize-summary", default="reports/image_size_standardization/summary.json")
    parser.add_argument("--archive-dir", default="reports/dataset_synchronization_20261120")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--coordinate-spaces", default="configs/annotation_coordinate_spaces.json")
    args = parser.parse_args()
    resizes = {r["image_id"]: r for r in json.loads(Path(args.resize_summary).read_text())["affected"]}
    verified_current = set(json.loads(Path(args.coordinate_spaces).read_text())["verified_current_pixel_manual_ids"])
    with Path("data/bboxes/bboxes_reviewed.csv").open(encoding="utf-8-sig", newline="") as handle:
        reviewed = {r["image_id"]: r for r in csv.DictReader(handle)}
    box_keys = ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")
    for record in resizes.values():
        with Image.open(record["path"]) as image:
            if image.size != (record["new_width"], record["new_height"]):
                raise ValueError(f"Image does not match resize record: {record['path']}")
    paths = sorted({Path(p) for p in DEFAULT_CSVS + DEFAULT_JSONLS}
                   | set(Path("annotations").rglob("*_manifest.jsonl"))
                   | {Path("data/visual_batches/manifest_with_visual_batches.csv")})
    plans = []
    for path in paths:
        if not path.exists():
            continue
        original = path.read_bytes()
        text = original.decode("utf-8-sig")
        is_csv = path.suffix == ".csv"
        if is_csv:
            reader = csv.DictReader(io.StringIO(text))
            fields = reader.fieldnames
            rows = list(reader)
        else:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        changed_ids = []
        updated = []
        for row in rows:
            original_row = row
            record = resizes.get(row.get("image_id"))
            if record is not None:
                reference = reviewed[row["image_id"]]
                box = row.get("bbox") or [row.get(k) for k in box_keys]
                same_manual = (reference.get("bbox_source") == "manual"
                               and all(v is not None for v in box)
                               and all(float(v) == float(reference[k]) for v, k in zip(box, box_keys)))
                manual_override = path.name == "manual_bbox_overrides.csv"
                if manual_override:
                    if not same_manual:
                        raise ValueError(f"Manual override differs from reference: {row['image_id']}")
                    row = dict(row, width=reference["width"], height=reference["height"])
                row, changed = synchronize_row(
                    row, record, bbox_in_current_pixels=same_manual and row["image_id"] in verified_current)
                if manual_override:
                    row.pop("width")
                    row.pop("height")
                    changed = any(float(row[k]) != float(original_row[k]) for k in box_keys)
                    if not changed:
                        row = original_row
                if changed:
                    changed_ids.append(row["image_id"])
            updated.append(row)
        if not changed_ids:
            continue
        if is_csv:
            buffer = io.StringIO(newline="")
            writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(updated)
            output = buffer.getvalue().encode("utf-8")
        else:
            # Preserve untouched lines byte-for-byte except the BOM, if present.
            output = "\n".join(json.dumps(row, ensure_ascii=False) if row.get("image_id") in changed_ids else line
                               for line, row in zip(text.splitlines(), updated)).encode("utf-8") + b"\n"
        plans.append((path, original, output, changed_ids))
    report = {"applied": args.apply, "resize_summary": args.resize_summary,
              "coordinate_spaces": args.coordinate_spaces,
              "verified_current_pixel_manual_ids": sorted(verified_current),
              "images_changed": 0, "split_assignments_changed": 0,
              "files": [{"path": str(p), "rows": len(ids), "image_ids": ids,
                         "sha256_before": hashlib.sha256(before).hexdigest(),
                         "sha256_after": hashlib.sha256(after).hexdigest()}
                        for p, before, after, ids in plans]}
    if args.apply and plans:
        archive = Path(args.archive_dir)
        # A complete copy of the reviewed annotation set preserves the training
        # snapshot, including unchanged validation and class mappings.
        if (archive / "summary.json").exists():
            raise FileExistsError(f"Use a fresh archive directory: {archive}")
        for path in Path("annotations/reviewed").glob("*"):
            if path.is_file():
                dest = archive / "originals" / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
        for path, original, output, _ in plans:
            dest = archive / "originals" / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(original)
            path.write_bytes(output)
        (archive / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"applied": args.apply, "files": [{"path": f["path"], "rows": f["rows"]}
                                                     for f in report["files"]]}, indent=2))


if __name__ == "__main__":
    main()
