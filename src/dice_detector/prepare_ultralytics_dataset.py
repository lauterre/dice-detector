from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import yaml

from .dataset import resolve_image_path
from .utils import read_jsonl


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def yolo_label(row: dict[str, Any], class_id: int) -> str:
    cx, cy, w, h = [float(v) for v in row["bbox_xywhn"]]
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    w = min(max(w, 0.0), 1.0)
    h = min(max(h, 0.0), 1.0)
    return f"{class_id} {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}\n"


def export_split(rows: list[dict[str, Any]], split: str, output_dir: Path, class_mode: str, file_mode: str) -> int:
    count = 0
    images_dir = output_dir / "images" / split
    labels_dir = output_dir / "labels" / split
    for row in rows:
        src = resolve_image_path(row["image_path"])
        if not src.exists():
            continue
        suffix = src.suffix.lower() or ".jpg"
        stem = str(row["image_id"])
        dst = images_dir / f"{stem}{suffix}"
        label_path = labels_dir / f"{stem}.txt"
        class_id = int(row["class_id"]) if class_mode == "class60" else 0
        link_or_copy(src, dst, file_mode)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text(yolo_label(row, class_id), encoding="utf-8")
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert dice manifests to an Ultralytics YOLO detection dataset.")
    parser.add_argument("--train", default="annotations/reviewed/train_manifest.jsonl")
    parser.add_argument("--valid", default="annotations/reviewed/valid_manifest.jsonl")
    parser.add_argument("--test", default="annotations/reviewed/test_manifest.jsonl")
    parser.add_argument("--class-names", default="annotations/reviewed/class_names.json")
    parser.add_argument("--output-dir", default="data/ultralytics/dice_class60")
    parser.add_argument("--class-mode", choices=["class60", "die"], default="class60")
    parser.add_argument("--file-mode", choices=["hardlink", "copy"], default="hardlink")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    train_rows = read_jsonl(args.train)
    valid_rows = read_jsonl(args.valid)
    test_rows = read_jsonl(args.test) if args.test else []
    if args.class_mode == "class60":
        class_names = json.loads(Path(args.class_names).read_text(encoding="utf-8"))
        names = {idx: name for idx, name in enumerate(class_names)}
    else:
        names = {0: "die"}
    counts = {
        "train": export_split(train_rows, "train", output_dir, args.class_mode, args.file_mode),
        "val": export_split(valid_rows, "val", output_dir, args.class_mode, args.file_mode),
        "test": export_split(test_rows, "test", output_dir, args.class_mode, args.file_mode) if test_rows else 0,
    }
    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test" if test_rows else "",
        "names": names,
    }
    yaml_path = output_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    summary = {"output_dir": str(output_dir), "data_yaml": str(yaml_path), "class_mode": args.class_mode, "counts": counts}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
