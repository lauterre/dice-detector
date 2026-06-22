from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def class_sort_key(name: str) -> tuple[int, int]:
    die, face = name.split("_", 1)
    return int(die.removeprefix("d")), int(face)


def class_names_from_rows(rows: list[dict[str, str]]) -> list[str]:
    names = {f"{row['die_name']}_{int(float(row['face_value']))}" for row in rows}
    return sorted(names, key=class_sort_key)


def clamp_bbox(row: dict[str, str]) -> list[int]:
    width = int(float(row["width"]))
    height = int(float(row["height"]))
    x1 = max(0, min(width - 1, int(float(row["bbox_x1"]))))
    y1 = max(0, min(height - 1, int(float(row["bbox_y1"]))))
    x2 = max(x1 + 1, min(width, int(float(row["bbox_x2"]))))
    y2 = max(y1 + 1, min(height, int(float(row["bbox_y2"]))))
    return [x1, y1, x2, y2]


def row_to_manifest(row: dict[str, str], class_to_id: dict[str, int]) -> dict[str, Any]:
    class_name = f"{row['die_name']}_{int(float(row['face_value']))}"
    bbox = clamp_bbox(row)
    width = int(float(row["width"]))
    height = int(float(row["height"]))
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    bw = bbox[2] - bbox[0]
    bh = bbox[3] - bbox[1]
    return {
        "image_id": row["image_id"],
        "image_path": row["combined_path"],
        "width": width,
        "height": height,
        "die_name": row["die_name"],
        "face_value": int(float(row["face_value"])),
        "class_name": class_name,
        "class_id": class_to_id[class_name],
        "source_clip_id": row.get("source_clip_id", ""),
        "source_batch_id": row.get("source_batch_id", ""),
        "die_instance_id": row.get("die_instance_id", ""),
        "visual_batch_id": row.get("visual_batch_id", ""),
        "split_group_id": row.get("split_group_id") or row.get("visual_batch_id") or row.get("source_clip_id", ""),
        "dataset_source": row.get("dataset_source", ""),
        "is_new_data": row.get("is_new_data", ""),
        "frame_index": row.get("frame_index", ""),
        "bbox": bbox,
        "bbox_xywhn": [cx / width, cy / height, bw / width, bh / height],
        "bbox_status": row.get("bbox_status", ""),
        "bbox_confidence": float(row.get("bbox_confidence", 0.0) or 0.0),
        "bbox_source": row.get("bbox_source", "auto"),
        "manual_review_status": row.get("manual_review_status", ""),
    }


def group_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        group_id = row.get("split_group_id") or row.get("visual_batch_id") or row.get("source_clip_id") or row["image_id"]
        groups[group_id].append(row)

    out: list[dict[str, Any]] = []
    for group_id, items in groups.items():
        class_counts = Counter(f"{row['die_name']}_{int(float(row['face_value']))}" for row in items)
        source_counts = Counter(row.get("dataset_source", "") for row in items)
        out.append(
            {
                "group_id": group_id,
                "rows": items,
                "size": len(items),
                "class_counts": class_counts,
                "dominant_class": class_counts.most_common(1)[0][0],
                "source_counts": source_counts,
            }
        )
    return out


def assign_group_splits(
    grouped: list[dict[str, Any]],
    valid_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, str]:
    rng = random.Random(seed)
    assignments = {group["group_id"]: "train" for group in grouped}
    groups_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for group in grouped:
        groups_by_class[group["dominant_class"]].append(group)

    for class_name, class_groups in sorted(groups_by_class.items()):
        total = sum(group["class_counts"].get(class_name, 0) for group in class_groups)
        if len(class_groups) < 3:
            continue
        targets = {
            "test": max(1, round(total * test_fraction)),
            "valid": max(1, round(total * valid_fraction)),
        }
        shuffled = list(class_groups)
        rng.shuffle(shuffled)
        # Prefer small visual groups for holdout so a single large video-like group
        # does not remove an entire class from training.
        shuffled.sort(key=lambda g: (g["size"], g["group_id"]))

        current = {"test": 0, "valid": 0}
        remaining_train = total
        min_train = max(1, round(total * 0.30))
        for group in shuffled:
            if current["test"] >= targets["test"] and current["valid"] >= targets["valid"]:
                break
            if assignments[group["group_id"]] != "train":
                continue
            class_rows = group["class_counts"].get(class_name, 0)
            if remaining_train - class_rows < min_train:
                continue
            split = min(("test", "valid"), key=lambda name: current[name] / max(targets[name], 1))
            if current[split] >= targets[split]:
                split = "valid" if split == "test" else "test"
            if current[split] >= targets[split]:
                continue
            assignments[group["group_id"]] = split
            current[split] += class_rows
            remaining_train -= class_rows
    return assignments


def summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "groups": len({row["split_group_id"] for row in rows}),
        "manual_rows": sum(1 for row in rows if row.get("bbox_source") == "manual"),
        "source_counts": dict(Counter(row.get("dataset_source", "") for row in rows)),
        "class_counts": dict(sorted(Counter(row["class_name"] for row in rows).items(), key=lambda kv: class_sort_key(kv[0]))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train/valid/test JSONL manifests from reviewed bbox CSV.")
    parser.add_argument("--input", default="data/visual_batches_reviewed/manifest_with_visual_batches.csv")
    parser.add_argument("--output-dir", default="annotations/reviewed")
    parser.add_argument("--valid-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = read_csv(Path(args.input))
    class_names = class_names_from_rows(rows)
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    grouped = group_rows(rows)
    assignments = assign_group_splits(grouped, args.valid_fraction, args.test_fraction, args.seed)

    split_rows = {"train": [], "valid": [], "test": []}
    group_lookup = {group["group_id"]: group for group in grouped}
    for group_id, split in assignments.items():
        for row in group_lookup[group_id]["rows"]:
            split_rows[split].append(row_to_manifest(row, class_to_id))

    out = Path(args.output_dir)
    for split, split_data in split_rows.items():
        split_data.sort(key=lambda row: row["image_id"])
        write_jsonl(out / f"{split}_manifest.jsonl", split_data)
    (out / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    split_group_sets = {
        split: {row["split_group_id"] for row in split_data}
        for split, split_data in split_rows.items()
    }
    overlaps = {
        "train_valid": sorted(split_group_sets["train"] & split_group_sets["valid"]),
        "train_test": sorted(split_group_sets["train"] & split_group_sets["test"]),
        "valid_test": sorted(split_group_sets["valid"] & split_group_sets["test"]),
    }
    summary = {
        "input": args.input,
        "output_dir": str(out),
        "class_count": len(class_names),
        "total_rows": len(rows),
        "split_summary": {split: summarize_split(split_data) for split, split_data in split_rows.items()},
        "group_overlap_counts": {name: len(values) for name, values in overlaps.items()},
        "manual_rows_total": sum(1 for row in rows if row.get("bbox_source") == "manual"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    if any(overlaps.values()):
        raise RuntimeError(f"Group leakage detected: { {k: v[:5] for k, v in overlaps.items() if v} }")


if __name__ == "__main__":
    main()
