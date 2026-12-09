from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .utils import read_jsonl


def validate_manifest(path: Path, expected_image_size: int | None = None) -> tuple[int, list[str], set[str]]:
    rows = read_jsonl(path)
    errors: list[str] = []
    groups: set[str] = set()
    for i, row in enumerate(rows):
        image_path = Path(row["image_path"])
        if not image_path.exists():
            errors.append(f"{path}:{i} missing image {image_path}")
        else:
            with Image.open(image_path) as image:
                if image.size != (row.get("width"), row.get("height")):
                    errors.append(f"{path}:{i} metadata size {(row.get('width'), row.get('height'))} != physical size {image.size}")
                if expected_image_size is not None and image.size != (expected_image_size, expected_image_size):
                    errors.append(f"{path}:{i} image size {image.size} != {expected_image_size}x{expected_image_size}")
        bbox = row.get("bbox")
        if not bbox or len(bbox) != 4:
            errors.append(f"{path}:{i} missing bbox")
            continue
        x1, y1, x2, y2 = [float(v) for v in bbox]
        width = float(row.get("width", 0))
        height = float(row.get("height", 0))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            errors.append(f"{path}:{i} invalid bbox {bbox} for {width}x{height}")
        if "class_id" not in row or "class_name" not in row:
            errors.append(f"{path}:{i} missing class metadata")
        groups.add(str(row.get("split_group_id") or row.get("visual_batch_id")
                       or row.get("source_clip_id") or row.get("die_instance_id")))
    return len(rows), errors, groups


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate annotated manifests and leakage-safe split.")
    parser.add_argument("--train", default="annotations/auto/train_manifest.jsonl")
    parser.add_argument("--valid", default="annotations/auto/valid_manifest.jsonl")
    parser.add_argument("--test", default="")
    parser.add_argument("--expected-image-size", type=int, default=0)
    args = parser.parse_args()

    expected_size = args.expected_image_size or None
    train_count, train_errors, train_groups = validate_manifest(Path(args.train), expected_size)
    valid_count, valid_errors, valid_groups = validate_manifest(Path(args.valid), expected_size)
    test_count = 0
    test_errors: list[str] = []
    test_groups: set[str] = set()
    if args.test:
        test_count, test_errors, test_groups = validate_manifest(Path(args.test), expected_size)
    overlap = train_groups & valid_groups
    train_test_overlap = train_groups & test_groups
    valid_test_overlap = valid_groups & test_groups
    errors = train_errors + valid_errors
    errors += test_errors
    if overlap:
        errors.append(f"group leakage: {sorted(overlap)[:10]}")
    if train_test_overlap:
        errors.append(f"train/test group leakage: {sorted(train_test_overlap)[:10]}")
    if valid_test_overlap:
        errors.append(f"valid/test group leakage: {sorted(valid_test_overlap)[:10]}")
    print(f"train_rows={train_count} valid_rows={valid_count} test_rows={test_count}")
    print(
        f"train_groups={len(train_groups)} valid_groups={len(valid_groups)} test_groups={len(test_groups)} "
        f"train_valid_overlap={len(overlap)} train_test_overlap={len(train_test_overlap)} "
        f"valid_test_overlap={len(valid_test_overlap)}"
    )
    if errors:
        for error in errors[:50]:
            print(f"ERROR {error}")
        raise SystemExit(1)
    print("dataset_ok=true")


if __name__ == "__main__":
    main()
