from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

LABEL_RE = re.compile(r"^(d\d+)_(\d+)")


@dataclass(frozen=True)
class ImageRow:
    image_id: str
    original_path: str
    combined_path: str
    original_split: str
    die_name: str
    face_value: int
    source_clip_id: str
    frame_index: int | None
    file_sha1: str
    dhash: str
    width: int
    height: int


class UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        item_list = list(items)
        self.parent = {item: item for item in item_list}
        self.size = {item: 1 for item in item_list}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, a: str, b: str) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def parse_label(path: Path) -> tuple[str, int]:
    die_name = path.parent.name
    match = LABEL_RE.match(path.stem)
    if match is None:
        raise ValueError(f"Cannot parse face value from {path}")
    parsed_die = match.group(1)
    if parsed_die != die_name:
        raise ValueError(f"Folder/stem label mismatch: {path}")
    return die_name, int(match.group(2))


def parse_frame_index(path: Path) -> int | None:
    last = path.stem.rsplit("_", 1)[-1]
    return int(last) if last.isdigit() else None


def source_clip_id(path: Path) -> str:
    parts = path.stem.split("_")
    if len(parts) >= 2:
        return "_".join(parts[:-1])
    return path.stem


def sha1_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def dhash_image(path: Path, hash_size: int = 8) -> tuple[str, int, int]:
    with Image.open(path) as im:
        im = im.convert("L")
        width, height = im.size
        small = im.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = list(small.getdata())
    bits = []
    row_width = hash_size + 1
    for y in range(hash_size):
        row = pixels[y * row_width:(y + 1) * row_width]
        for x in range(hash_size):
            bits.append(1 if row[x] > row[x + 1] else 0)
    value = 0
    for bit in bits:
        value = (value << 1) | bit
    return f"{value:016x}", width, height


def hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def iter_images(dice_root: Path) -> Iterable[tuple[str, Path]]:
    for split in ("train", "valid"):
        split_dir = dice_root / split
        if not split_dir.exists():
            continue
        for path in sorted(split_dir.glob("d*/*.jpg")):
            yield split, path


def unique_combined_name(path: Path, split: str, die_name: str, face_value: int, file_sha1: str) -> str:
    suffix = file_sha1[:10]
    return f"{die_name}_{face_value}_{split}_{path.stem}_{suffix}{path.suffix.lower()}"


def build_combined_dataset(dice_root: Path, output_dir: Path, overwrite: bool = False) -> list[ImageRow]:
    combined_root = output_dir / "images"
    combined_root.mkdir(parents=True, exist_ok=True)
    rows: list[ImageRow] = []

    for idx, (split, path) in enumerate(iter_images(dice_root), start=1):
        die_name, face_value = parse_label(path)
        file_sha1 = sha1_file(path)
        dhash, width, height = dhash_image(path)
        die_dir = combined_root / die_name
        die_dir.mkdir(parents=True, exist_ok=True)
        new_name = unique_combined_name(path, split, die_name, face_value, file_sha1)
        combined_path = die_dir / new_name
        if overwrite or not combined_path.exists():
            shutil.copy2(path, combined_path)
        image_id = f"img_{idx:06d}"
        rows.append(
            ImageRow(
                image_id=image_id,
                original_path=str(path).replace("\\", "/"),
                combined_path=str(combined_path).replace("\\", "/"),
                original_split=split,
                die_name=die_name,
                face_value=face_value,
                source_clip_id=source_clip_id(path),
                frame_index=parse_frame_index(path),
                file_sha1=file_sha1,
                dhash=dhash,
                width=width,
                height=height,
            )
        )
    return rows


def write_rows_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_rows_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_manifest(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def find_similar_pairs(
    rows: list[dict],
    max_hamming: int,
    include_same_clip: bool,
    max_pairs_per_image: int,
) -> list[dict]:
    by_die: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_die[row["die_name"]].append(row)

    pairs: list[dict] = []
    per_image_counts: Counter[str] = Counter()
    for die_name, die_rows in sorted(by_die.items()):
        print(f"Comparing {die_name}: {len(die_rows)} images")
        for i, left in enumerate(die_rows):
            candidates: list[tuple[int, dict]] = []
            for right in die_rows[i + 1:]:
                if not include_same_clip and left["source_clip_id"] == right["source_clip_id"]:
                    continue
                dist = hamming_hex(left["dhash"], right["dhash"])
                if dist <= max_hamming:
                    candidates.append((dist, right))
            candidates.sort(key=lambda item: item[0])
            for dist, right in candidates:
                if per_image_counts[left["image_id"]] >= max_pairs_per_image:
                    break
                if per_image_counts[right["image_id"]] >= max_pairs_per_image:
                    continue
                pairs.append(
                    {
                        "left_image_id": left["image_id"],
                        "right_image_id": right["image_id"],
                        "hamming_distance": dist,
                        "die_name": die_name,
                        "left_face_value": left["face_value"],
                        "right_face_value": right["face_value"],
                        "left_source_clip_id": left["source_clip_id"],
                        "right_source_clip_id": right["source_clip_id"],
                        "left_path": left["combined_path"],
                        "right_path": right["combined_path"],
                    }
                )
                per_image_counts[left["image_id"]] += 1
                per_image_counts[right["image_id"]] += 1
    return pairs


def build_visual_groups(rows: list[dict], pairs: list[dict]) -> list[dict]:
    uf = UnionFind(row["image_id"] for row in rows)

    by_clip: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        by_clip[f"{row['die_name']}::{row['source_clip_id']}"].append(row["image_id"])
    for image_ids in by_clip.values():
        first = image_ids[0]
        for image_id in image_ids[1:]:
            uf.union(first, image_id)

    for pair in pairs:
        uf.union(pair["left_image_id"], pair["right_image_id"])

    components: dict[str, list[dict]] = defaultdict(list)
    by_id = {row["image_id"]: row for row in rows}
    for image_id in by_id:
        components[uf.find(image_id)].append(by_id[image_id])

    group_rows: list[dict] = []
    for group_idx, (_, items) in enumerate(sorted(components.items(), key=lambda kv: (-len(kv[1]), kv[0])), start=1):
        die_counts = Counter(row["die_name"] for row in items)
        face_counts = Counter(row["face_value"] for row in items)
        split_counts = Counter(row["original_split"] for row in items)
        group_rows.append(
            {
                "visual_group_id": f"vg_{group_idx:05d}",
                "image_count": len(items),
                "die_names": ";".join(sorted(die_counts)),
                "dominant_die_name": die_counts.most_common(1)[0][0],
                "face_values": ";".join(str(v) for v in sorted(face_counts)),
                "original_splits": ";".join(f"{k}:{v}" for k, v in sorted(split_counts.items())),
                "source_clip_ids": ";".join(sorted({row["source_clip_id"] for row in items})),
                "image_ids": ";".join(sorted(row["image_id"] for row in items)),
            }
        )
    return group_rows


def build_clip_groups(rows: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        group_key = f"{row['die_name']}::{row['source_clip_id']}"
        groups[group_key].append(row)

    group_rows: list[dict] = []
    for group_idx, (_, items) in enumerate(sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])), start=1):
        die_counts = Counter(row["die_name"] for row in items)
        face_counts = Counter(row["face_value"] for row in items)
        split_counts = Counter(row["original_split"] for row in items)
        group_rows.append(
            {
                "visual_group_id": f"clip_{group_idx:05d}",
                "image_count": len(items),
                "die_names": ";".join(sorted(die_counts)),
                "dominant_die_name": die_counts.most_common(1)[0][0],
                "face_values": ";".join(str(v) for v in sorted(face_counts)),
                "original_splits": ";".join(f"{k}:{v}" for k, v in sorted(split_counts.items())),
                "source_clip_ids": ";".join(sorted({row["source_clip_id"] for row in items})),
                "image_ids": ";".join(sorted(row["image_id"] for row in items)),
            }
        )
    return group_rows


def assign_suggested_split(rows: list[dict], group_rows: list[dict], valid_fraction: float, seed: int) -> list[dict]:
    image_to_group: dict[str, str] = {}
    group_sizes: dict[str, int] = {}
    group_die: dict[str, str] = {}
    for group in group_rows:
        group_id = group["visual_group_id"]
        group_sizes[group_id] = int(group["image_count"])
        group_die[group_id] = group["dominant_die_name"]
        for image_id in group["image_ids"].split(";"):
            image_to_group[image_id] = group_id

    groups = list(group_sizes)
    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=lambda g: group_sizes[g], reverse=True)

    total_by_die = Counter(row["die_name"] for row in rows)
    target_by_die = {die: max(1, round(count * valid_fraction)) for die, count in total_by_die.items()}
    valid_by_die: Counter[str] = Counter()
    group_split: dict[str, str] = {}

    for group_id in groups:
        die = group_die[group_id]
        if valid_by_die[die] < target_by_die[die]:
            group_split[group_id] = "valid"
            valid_by_die[die] += group_sizes[group_id]
        else:
            group_split[group_id] = "train"

    out = []
    for row in rows:
        group_id = image_to_group[row["image_id"]]
        enriched = dict(row)
        enriched["visual_group_id"] = group_id
        enriched["suggested_split"] = group_split[group_id]
        out.append(enriched)
    return out


def command_build(args: argparse.Namespace) -> None:
    rows = build_combined_dataset(Path(args.dice_root), Path(args.output_dir), overwrite=args.overwrite)
    dict_rows = [row.__dict__ for row in rows]
    out = Path(args.output_dir)
    write_rows_csv(out / "manifest.csv", dict_rows)
    write_rows_jsonl(out / "manifest.jsonl", dict_rows)
    counts = Counter(row.die_name for row in rows)
    print(f"Combined images: {len(rows)}")
    print(f"By die: {dict(sorted(counts.items()))}")
    print(f"Wrote: {out / 'manifest.csv'}")


def command_similarity(args: argparse.Namespace) -> None:
    manifest = Path(args.combined_dir) / "manifest.csv"
    rows = read_manifest(manifest)
    pairs = find_similar_pairs(
        rows,
        max_hamming=args.max_hamming,
        include_same_clip=args.include_same_clip,
        max_pairs_per_image=args.max_pairs_per_image,
    )
    group_rows = build_visual_groups(rows, pairs)
    clip_group_rows = build_clip_groups(rows)
    split_rows = assign_suggested_split(rows, group_rows, args.valid_fraction, args.seed)
    clip_split_rows = assign_suggested_split(rows, clip_group_rows, args.valid_fraction, args.seed)

    out = Path(args.output_dir)
    write_rows_csv(out / "similar_pairs.csv", pairs)
    write_rows_csv(out / "visual_groups.csv", group_rows)
    write_rows_csv(out / "suggested_split.csv", split_rows)
    write_rows_csv(out / "clip_groups.csv", clip_group_rows)
    write_rows_csv(out / "suggested_split_by_clip.csv", clip_split_rows)

    print(f"Similar pairs: {len(pairs)}")
    print(f"Visual groups: {len(group_rows)}")
    print(f"Clip groups: {len(clip_group_rows)}")
    print(f"Wrote: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge dice images and build visual-similarity groups.")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-combined")
    build.add_argument("--dice-root", default="dice")
    build.add_argument("--output-dir", default="data/combined")
    build.add_argument("--overwrite", action="store_true")
    build.set_defaults(func=command_build)

    sim = sub.add_parser("find-similar")
    sim.add_argument("--combined-dir", default="data/combined")
    sim.add_argument("--output-dir", default="data/similarity")
    sim.add_argument("--max-hamming", type=int, default=6)
    sim.add_argument("--max-pairs-per-image", type=int, default=5)
    sim.add_argument("--include-same-clip", action="store_true")
    sim.add_argument("--valid-fraction", type=float, default=0.15)
    sim.add_argument("--seed", type=int, default=42)
    sim.set_defaults(func=command_similarity)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
