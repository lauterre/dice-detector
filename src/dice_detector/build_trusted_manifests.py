from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import read_jsonl, write_jsonl


TRUSTED_MANUAL_STATUSES = {"corrected", "ok"}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, low_memory=False)


def load_bbox_table(bboxes_path: Path, quality_path: Path) -> pd.DataFrame:
    bboxes = read_csv(bboxes_path)
    quality = read_csv(quality_path) if quality_path.exists() else pd.DataFrame()
    if not quality.empty and "image_id" in quality.columns:
        keep = [col for col in ["image_id", "qa_priority", "qa_flags", "qa_risk_score"] if col in quality.columns]
        bboxes = bboxes.drop(columns=[col for col in keep if col != "image_id" and col in bboxes.columns], errors="ignore")
        bboxes = bboxes.merge(quality[keep], on="image_id", how="left", validate="one_to_one")
    for col in ["bbox_source", "bbox_status", "manual_review_status", "qa_priority", "qa_flags"]:
        if col not in bboxes.columns:
            bboxes[col] = ""
        bboxes[col] = bboxes[col].fillna("").astype(str)
    bboxes["bbox_confidence"] = pd.to_numeric(bboxes.get("bbox_confidence", 0.0), errors="coerce").fillna(0.0)
    return bboxes


def trusted_mask(df: pd.DataFrame, auto_min_confidence: float, max_auto_risk: float) -> pd.Series:
    manual_ok = (
        df["bbox_source"].str.lower().eq("manual")
        & df["manual_review_status"].str.lower().isin(TRUSTED_MANUAL_STATUSES)
    )
    auto_ok = (
        df["bbox_source"].str.lower().eq("auto")
        & df["bbox_status"].str.lower().eq("auto")
        & (df["bbox_confidence"] >= auto_min_confidence)
        & df["qa_priority"].str.lower().eq("low")
        & df["qa_flags"].eq("")
        & (pd.to_numeric(df.get("qa_risk_score", 0.0), errors="coerce").fillna(0.0) <= max_auto_risk)
    )
    return manual_ok | auto_ok


def coverage_candidate_mask(df: pd.DataFrame, auto_min_confidence: float, max_auto_risk: float) -> pd.Series:
    manual_ok = (
        df["bbox_source"].str.lower().eq("manual")
        & df["manual_review_status"].str.lower().isin(TRUSTED_MANUAL_STATUSES)
    )
    low_risk_auto = (
        df["bbox_source"].str.lower().eq("auto")
        & df["bbox_status"].str.lower().eq("auto")
        & (df["bbox_confidence"] >= auto_min_confidence)
        & df["qa_priority"].str.lower().eq("low")
        & (pd.to_numeric(df.get("qa_risk_score", 0.0), errors="coerce").fillna(0.0) <= max_auto_risk)
    )
    return manual_ok | low_risk_auto


def update_manifest_row(row: dict[str, Any], bbox_row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    width = float(bbox_row.get("width", row.get("width", 480)))
    height = float(bbox_row.get("height", row.get("height", 480)))
    box = [
        float(bbox_row["bbox_x1"]),
        float(bbox_row["bbox_y1"]),
        float(bbox_row["bbox_x2"]),
        float(bbox_row["bbox_y2"]),
    ]
    out["width"] = int(round(width))
    out["height"] = int(round(height))
    out["bbox"] = box
    out["bbox_xywhn"] = [
        ((box[0] + box[2]) / 2.0) / width,
        ((box[1] + box[3]) / 2.0) / height,
        (box[2] - box[0]) / width,
        (box[3] - box[1]) / height,
    ]
    for col in ["bbox_status", "bbox_confidence", "bbox_source", "manual_review_status"]:
        out[col] = bbox_row.get(col, out.get(col, ""))
    out["trusted_bbox"] = True
    return out


def filter_split(
    manifest_path: Path,
    bbox_by_id: dict[str, dict[str, Any]],
    trusted_ids: set[str],
) -> list[dict[str, Any]]:
    rows = read_jsonl(manifest_path)
    out = []
    for row in rows:
        image_id = str(row["image_id"])
        if image_id not in trusted_ids or image_id not in bbox_by_id:
            continue
        out.append(update_manifest_row(row, bbox_by_id[image_id]))
    return out


def ensure_train_coverage(
    train_manifest_path: Path,
    train_rows: list[dict[str, Any]],
    all_bbox_by_id: dict[str, dict[str, Any]],
    coverage_ids: set[str],
    min_per_class: int,
) -> list[dict[str, Any]]:
    if min_per_class <= 0:
        return train_rows
    out = list(train_rows)
    selected_ids = {str(row["image_id"]) for row in out}
    counts: dict[str, int] = {}
    for row in out:
        counts[str(row["class_name"])] = counts.get(str(row["class_name"]), 0) + 1

    source_rows = read_jsonl(train_manifest_path)
    candidates_by_class: dict[str, list[dict[str, Any]]] = {}
    for row in source_rows:
        image_id = str(row["image_id"])
        if image_id in selected_ids or image_id not in coverage_ids or image_id not in all_bbox_by_id:
            continue
        candidates_by_class.setdefault(str(row["class_name"]), []).append(row)

    for class_name, candidates in sorted(candidates_by_class.items()):
        needed = max(0, min_per_class - counts.get(class_name, 0))
        if needed <= 0:
            continue
        candidates = sorted(candidates, key=lambda r: str(r["image_id"]))
        for row in candidates[:needed]:
            image_id = str(row["image_id"])
            out.append(update_manifest_row(row, all_bbox_by_id[image_id]))
            selected_ids.add(image_id)
            counts[class_name] = counts.get(class_name, 0) + 1
    return out


def summarize(rows_by_split: dict[str, list[dict[str, Any]]], output_dir: Path, args: argparse.Namespace) -> None:
    summary = {
        "output_dir": str(output_dir),
        "criteria": {
            "manual_statuses": sorted(TRUSTED_MANUAL_STATUSES),
            "auto_min_confidence": args.auto_min_confidence,
            "auto_max_risk": args.auto_max_risk,
            "auto_requires_bbox_status": "auto",
            "auto_requires_qa_priority": "low",
            "auto_requires_empty_qa_flags": True,
        },
        "splits": {},
    }
    for split, rows in rows_by_split.items():
        source_counts: dict[str, int] = {}
        class_counts: dict[str, int] = {}
        source_bbox_counts: dict[str, int] = {}
        for row in rows:
            source_counts[str(row.get("dataset_source", ""))] = source_counts.get(str(row.get("dataset_source", "")), 0) + 1
            class_counts[str(row.get("class_name", ""))] = class_counts.get(str(row.get("class_name", "")), 0) + 1
            source_bbox_counts[str(row.get("bbox_source", ""))] = source_bbox_counts.get(str(row.get("bbox_source", "")), 0) + 1
        summary["splits"][split] = {
            "rows": len(rows),
            "source_counts": source_counts,
            "bbox_source_counts": source_bbox_counts,
            "class_count": len(class_counts),
            "class_counts": dict(sorted(class_counts.items())),
        }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train/valid/test manifests using only trusted bounding boxes.")
    parser.add_argument("--source-dir", default="annotations/reviewed")
    parser.add_argument("--bboxes", default="data/bboxes/bboxes_reviewed.csv")
    parser.add_argument("--quality", default="reports/global_bbox_qa/bbox_quality_all.csv")
    parser.add_argument("--output-dir", default="annotations/experimentos/trusted_v1")
    parser.add_argument("--auto-min-confidence", type=float, default=0.85)
    parser.add_argument("--auto-max-risk", type=float, default=24.0)
    parser.add_argument(
        "--min-train-per-class",
        type=int,
        default=0,
        help=(
            "If >0, add low-risk coverage candidates to train until each class has at least this many examples. "
            "This can include low-priority QA-flagged boxes, so use it for experiments, not final QA."
        ),
    )
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bboxes = load_bbox_table(Path(args.bboxes), Path(args.quality))
    trusted = bboxes[trusted_mask(bboxes, args.auto_min_confidence, args.auto_max_risk)].copy()
    trusted_ids = set(trusted["image_id"].astype(str))
    bbox_by_id = {str(row["image_id"]): row.to_dict() for _, row in trusted.iterrows()}
    all_bbox_by_id = {str(row["image_id"]): row.to_dict() for _, row in bboxes.iterrows()}
    coverage_ids = set(
        bboxes[coverage_candidate_mask(bboxes, args.auto_min_confidence, args.auto_max_risk)]["image_id"].astype(str)
    )

    rows_by_split = {}
    for split in ["train", "valid", "test"]:
        manifest_path = source_dir / f"{split}_manifest.jsonl"
        rows = filter_split(manifest_path, bbox_by_id, trusted_ids)
        if split == "train":
            rows = ensure_train_coverage(
                manifest_path,
                rows,
                all_bbox_by_id,
                coverage_ids,
                min_per_class=args.min_train_per_class,
            )
        rows_by_split[split] = rows
        write_jsonl(output_dir / f"{split}_manifest.jsonl", rows)

    class_names_src = source_dir / "class_names.json"
    if class_names_src.exists():
        shutil.copy2(class_names_src, output_dir / "class_names.json")
    summarize(rows_by_split, output_dir, args)
    print(json.dumps({
        "output_dir": str(output_dir),
        "trusted_total": int(len(trusted)),
        "splits": {split: len(rows) for split, rows in rows_by_split.items()},
        "summary": str(output_dir / "summary.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
