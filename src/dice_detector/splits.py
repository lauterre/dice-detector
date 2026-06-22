from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

from .annotations import class_names_from_rows, read_source_manifest
from .utils import ensure_dir, write_jsonl


def make_grouped_split(rows: list[dict], valid_size: float, seed: int) -> tuple[list[dict], list[dict]]:
    groups = [row.get("source_clip_id") or row.get("die_instance_id") for row in rows]
    labels = [f"{row['die_name']}_{row['face_value']}" for row in rows]
    splitter = GroupShuffleSplit(n_splits=1, test_size=valid_size, random_state=seed)
    train_idx, valid_idx = next(splitter.split(rows, labels, groups))
    train = [rows[i] for i in train_idx]
    valid = [rows[i] for i in valid_idx]
    return train, valid


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-safe grouped split from existing manifests.")
    parser.add_argument("--manifest-dir", default="dice/manifests/clip_holdout_v1")
    parser.add_argument("--output-dir", default="dice/manifests/grouped_v2")
    parser.add_argument("--valid-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest_dir = Path(args.manifest_dir)
    rows = read_source_manifest(manifest_dir / "train_manifest.jsonl")
    rows.extend(read_source_manifest(manifest_dir / "valid_manifest.jsonl"))

    by_path = {row["image_path"]: row for row in rows}
    rows = list(by_path.values())
    train, valid = make_grouped_split(rows, args.valid_size, args.seed)

    output_dir = ensure_dir(args.output_dir)
    write_jsonl(output_dir / "train_manifest.jsonl", train)
    write_jsonl(output_dir / "valid_manifest.jsonl", valid)

    train_groups = {row.get("source_clip_id") for row in train}
    valid_groups = {row.get("source_clip_id") for row in valid}
    overlap = train_groups & valid_groups
    if overlap:
        raise RuntimeError(f"Group leakage detected: {sorted(overlap)[:5]}")

    counts = defaultdict(int)
    for row in train + valid:
        counts[f"{row['die_name']}_{row['face_value']}"] += 1
    print(f"Wrote {len(train)} train and {len(valid)} valid rows.")
    print(f"Classes: {len(class_names_from_rows(train + valid))}; examples: {sum(counts.values())}")


if __name__ == "__main__":
    main()
