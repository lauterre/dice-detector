from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

from .utils import normalize_path

LABEL_RE = re.compile(r"^(d\d+)_(\d+)")

FIELDNAMES = [
    "image_id",
    "original_path",
    "combined_path",
    "original_split",
    "die_name",
    "face_value",
    "source_clip_id",
    "source_batch_id",
    "die_instance_id",
    "frame_index",
    "file_sha1",
    "dhash",
    "width",
    "height",
    "dataset_source",
    "is_new_data",
    "source_label",
    "source_original_path",
    "source_output_name",
    "source_width",
    "source_height",
    "output_width",
    "output_height",
    "was_non_square",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDNAMES})


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({field: row.get(field, "") for field in FIELDNAMES}, ensure_ascii=False) + "\n")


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


def parse_label(text: str) -> tuple[str, int]:
    match = LABEL_RE.match(text)
    if not match:
        raise ValueError(f"Cannot parse label from {text}")
    return match.group(1), int(match.group(2))


def parse_frame_index(output_name: str) -> int | None:
    stem = Path(output_name).stem
    last = stem.rsplit("_", 1)[-1]
    return int(last) if last.isdigit() else None


def normalize_existing_row(row: dict[str, str]) -> dict[str, object]:
    die_name = row.get("die_name", "")
    face_value = row.get("face_value", "")
    source_clip_id = row.get("source_clip_id", "")
    dataset_source = row.get("dataset_source") or "original_video_frames"
    is_new_data = row.get("is_new_data") or "0"
    source_label = row.get("source_label") or (f"{die_name}_{face_value}" if die_name and face_value else "")
    source_batch_id = row.get("source_batch_id") or f"{dataset_source}::{source_label}::{source_clip_id}"
    die_instance_id = row.get("die_instance_id") or source_batch_id
    out = {field: row.get(field, "") for field in FIELDNAMES}
    out.update(
        {
            "dataset_source": dataset_source,
            "is_new_data": is_new_data,
            "source_label": source_label,
            "source_batch_id": source_batch_id,
            "die_instance_id": die_instance_id,
            "source_output_name": row.get("source_output_name") or Path(row.get("original_path", "")).name,
            "output_width": row.get("output_width") or row.get("width", ""),
            "output_height": row.get("output_height") or row.get("height", ""),
        }
    )
    return out


def next_image_index(rows: list[dict[str, object]]) -> int:
    max_idx = 0
    for row in rows:
        image_id = str(row.get("image_id", ""))
        if image_id.startswith("img_"):
            try:
                max_idx = max(max_idx, int(image_id.removeprefix("img_")))
            except ValueError:
                pass
    return max_idx + 1


def make_combined_name(die_name: str, face_value: int, output_name: str, file_sha1: str) -> str:
    suffix = file_sha1[:10]
    stem = Path(output_name).stem
    return f"{die_name}_{face_value}_dados480_{stem}_{suffix}.jpg"


def build_new_rows(
    dados_root: Path,
    combined_images_root: Path,
    start_idx: int,
    overwrite: bool,
) -> list[dict[str, object]]:
    source_manifest = read_csv(dados_root / "manifest.csv")
    manifest_by_name = {row["OutputName"]: row for row in source_manifest}
    image_paths = sorted(dados_root.glob("*.jpg"))
    rows: list[dict[str, object]] = []

    for offset, image_path in enumerate(image_paths):
        meta = manifest_by_name.get(image_path.name, {})
        label = meta.get("Label") or image_path.stem.rsplit("_", 1)[0]
        die_name, face_value = parse_label(label)
        frame_index = parse_frame_index(image_path.name)
        file_sha1 = sha1_file(image_path)
        dhash, width, height = dhash_image(image_path)

        die_dir = combined_images_root / die_name
        die_dir.mkdir(parents=True, exist_ok=True)
        combined_path = die_dir / make_combined_name(die_name, face_value, image_path.name, file_sha1)
        if overwrite or not combined_path.exists():
            shutil.copy2(image_path, combined_path)

        source_label = f"{die_name}_{face_value}"
        coarse_batch_id = f"dados480::{source_label}"
        rows.append(
            {
                "image_id": f"img_{start_idx + offset:06d}",
                "original_path": normalize_path(image_path),
                "combined_path": normalize_path(combined_path),
                "original_split": "dados480",
                "die_name": die_name,
                "face_value": face_value,
                "source_clip_id": f"dados480::{source_label}::{frame_index:04d}" if frame_index is not None else f"dados480::{source_label}::{image_path.stem}",
                "source_batch_id": coarse_batch_id,
                "die_instance_id": coarse_batch_id,
                "frame_index": frame_index if frame_index is not None else "",
                "file_sha1": file_sha1,
                "dhash": dhash,
                "width": width,
                "height": height,
                "dataset_source": "dados480",
                "is_new_data": "1",
                "source_label": source_label,
                "source_original_path": meta.get("SourcePath", ""),
                "source_output_name": image_path.name,
                "source_width": meta.get("SourceWidth", ""),
                "source_height": meta.get("SourceHeight", ""),
                "output_width": meta.get("OutputWidth", width),
                "output_height": meta.get("OutputHeight", height),
                "was_non_square": meta.get("WasNonSquare", ""),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Add data/Dados_480 images to the combined dice manifest.")
    parser.add_argument("--dados-root", default="data/Dados_480")
    parser.add_argument("--combined-dir", default="data/combined")
    parser.add_argument("--overwrite-images", action="store_true")
    args = parser.parse_args()

    dados_root = Path(args.dados_root)
    combined_dir = Path(args.combined_dir)
    manifest_path = combined_dir / "manifest.csv"
    combined_images_root = combined_dir / "images"
    combined_images_root.mkdir(parents=True, exist_ok=True)

    existing = [normalize_existing_row(row) for row in read_csv(manifest_path)]
    base_rows = [
        row for row in existing
        if row.get("dataset_source") != "dados480" and not str(row.get("original_path", "")).startswith("data/Dados_480/")
    ]
    new_rows = build_new_rows(dados_root, combined_images_root, next_image_index(base_rows), args.overwrite_images)
    rows = base_rows + new_rows

    write_csv(manifest_path, rows)
    write_jsonl(combined_dir / "manifest.jsonl", rows)

    counts = Counter(f"{row['die_name']}_{row['face_value']}" for row in new_rows)
    summary = {
        "combined_manifest": normalize_path(manifest_path),
        "base_rows": len(base_rows),
        "new_rows": len(new_rows),
        "total_rows": len(rows),
        "new_dataset_source": "dados480",
        "new_label_counts": dict(sorted(counts.items())),
    }
    (combined_dir / "dados480_integration_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
