from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUALITY_CSV = REPO_ROOT / "reports" / "global_bbox_qa" / "bbox_quality_all.csv"
DEFAULT_REVIEWED_CSV = REPO_ROOT / "data" / "bboxes" / "bboxes_reviewed.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "reports" / "auto_bbox_refinement"

PROPOSAL_COLUMNS = [
    "image_id",
    "original_path",
    "combined_path",
    "die_name",
    "face_value",
    "bbox_source",
    "qa_priority",
    "qa_risk_score",
    "qa_flags",
    "current_bbox_x1",
    "current_bbox_y1",
    "current_bbox_x2",
    "current_bbox_y2",
    "proposed_bbox_x1",
    "proposed_bbox_y1",
    "proposed_bbox_x2",
    "proposed_bbox_y2",
    "current_area_px",
    "proposed_area_px",
    "proposed_area_ratio_vs_current",
    "current_image_area_ratio",
    "proposed_image_area_ratio",
    "current_aspect_ratio",
    "proposed_aspect_ratio",
    "qa_alt_score",
    "qa_alt_iou",
    "proposal_score",
    "proposal_reason",
]


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.exists():
        return cwd_candidate
    return REPO_ROOT / candidate


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, low_memory=False)


def require_columns(df: pd.DataFrame, columns: list[str], path: Path) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")


def numeric_value(row: pd.Series, key: str, default: float = np.nan) -> float:
    try:
        value = float(row.get(key, default))
    except (TypeError, ValueError):
        return default
    if pd.isna(value):
        return default
    return float(value)


def int_box(row: pd.Series, prefix: str) -> tuple[int, int, int, int]:
    values = [
        numeric_value(row, f"{prefix}_x1"),
        numeric_value(row, f"{prefix}_y1"),
        numeric_value(row, f"{prefix}_x2"),
        numeric_value(row, f"{prefix}_y2"),
    ]
    if any(pd.isna(value) for value in values):
        raise ValueError(f"Missing coordinates for {prefix}")
    return tuple(int(round(value)) for value in values)


def row_box(row: pd.Series) -> tuple[int, int, int, int]:
    return (
        int(round(numeric_value(row, "bbox_x1"))),
        int(round(numeric_value(row, "bbox_y1"))),
        int(round(numeric_value(row, "bbox_x2"))),
        int(round(numeric_value(row, "bbox_y2"))),
    )


def box_area(box: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def box_aspect(box: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) / max(1, y2 - y1)


def box_in_bounds(box: tuple[int, int, int, int], width: int, height: int) -> bool:
    x1, y1, x2, y2 = box
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, int(x1)))
    y1 = max(0, min(height - 1, int(y1)))
    x2 = max(x1 + 1, min(width, int(x2)))
    y2 = max(y1 + 1, min(height, int(y2)))
    return x1, y1, x2, y2


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = box_area(a) + box_area(b) - inter
    return inter / max(union, 1)


def center_inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = inner
    ox1, oy1, ox2, oy2 = outer
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return ox1 <= cx <= ox2 and oy1 <= cy <= oy2


def load_inputs(quality_csv: Path, reviewed_csv: Path) -> pd.DataFrame:
    quality = read_csv(quality_csv)
    reviewed = read_csv(reviewed_csv)

    require_columns(
        quality,
        [
            "image_id",
            "qa_alt_box_x1",
            "qa_alt_box_y1",
            "qa_alt_box_x2",
            "qa_alt_box_y2",
            "qa_alt_area_ratio_vs_current",
            "qa_flags",
        ],
        quality_csv,
    )
    require_columns(
        reviewed,
        ["image_id", "bbox_source", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "width", "height"],
        reviewed_csv,
    )

    # Reviewed files may already carry stale QA columns from earlier review runs.
    # Keep bbox/manual state from reviewed, and merge fresh QA metrics from quality_csv.
    stale_qa_cols = [col for col in reviewed.columns if col.startswith("qa_")]
    if stale_qa_cols:
        reviewed = reviewed.drop(columns=stale_qa_cols)

    qa_cols = [
        col
        for col in [
            "image_id",
            "qa_risk_score",
            "qa_priority",
            "qa_flags",
            "qa_bbox_area_ratio",
            "qa_bbox_aspect_ratio",
            "qa_alt_box_x1",
            "qa_alt_box_y1",
            "qa_alt_box_x2",
            "qa_alt_box_y2",
            "qa_alt_score",
            "qa_alt_area_ratio_vs_current",
            "qa_alt_iou",
        ]
        if col in quality.columns
    ]
    merged = reviewed.merge(quality[qa_cols], on="image_id", how="left", validate="one_to_one")
    for col in ["bbox_source", "qa_priority", "qa_flags"]:
        if col not in merged.columns:
            merged[col] = ""
        merged[col] = merged[col].fillna("").astype(str)
    return merged


def current_loose_reasons(row: pd.Series, args: argparse.Namespace) -> list[str]:
    flags = {flag for flag in str(row.get("qa_flags", "")).split(";") if flag}
    current_box = row_box(row)
    width = int(round(numeric_value(row, "width", 0)))
    height = int(round(numeric_value(row, "height", 0)))
    image_area = max(1, width * height)
    current_area_ratio = box_area(current_box) / image_area
    current_axis_ratio = max(
        (current_box[2] - current_box[0]) / max(width, 1),
        (current_box[3] - current_box[1]) / max(height, 1),
    )

    reasons: list[str] = []
    if current_area_ratio >= args.current_large_area_threshold:
        reasons.append(f"large_area>={args.current_large_area_threshold:g}")
    if current_axis_ratio >= args.current_dominates_axis_threshold:
        reasons.append(f"dominates_axis>={args.current_dominates_axis_threshold:g}")
    if flags.intersection({"loose_box_candidate", "possible_loose_box"}):
        reasons.append("qa_loose_box_candidate")
    if flags.intersection({"large_box", "very_large_box", "moderately_large_box"}):
        reasons.append("qa_large_box_flag")
    if flags.intersection({"dominates_axis"}):
        reasons.append("qa_dominates_axis_flag")
    return reasons


def proposal_for_row(row: pd.Series, args: argparse.Namespace) -> dict[str, object] | None:
    if str(row.get("bbox_source", "")).strip().lower() == "manual":
        return None

    loose_reasons = current_loose_reasons(row, args)
    if not loose_reasons:
        return None

    width = int(round(numeric_value(row, "width", 0)))
    height = int(round(numeric_value(row, "height", 0)))
    if width <= 0 or height <= 0:
        return None

    current_box = row_box(row)
    try:
        proposed_box = int_box(row, "qa_alt_box")
    except ValueError:
        return None
    current_area = box_area(current_box)
    proposed_area = box_area(proposed_box)
    if current_area <= 0 or proposed_area <= 0:
        return None
    if proposed_area >= current_area:
        return None
    if not box_in_bounds(current_box, width, height):
        return None
    if not box_in_bounds(proposed_box, width, height):
        return None

    relative_area = proposed_area / max(current_area, 1)
    image_area = max(1, width * height)
    proposed_image_area_ratio = proposed_area / image_area
    proposed_aspect = box_aspect(proposed_box)
    overlap = numeric_value(row, "qa_alt_iou", np.nan)
    if pd.isna(overlap):
        overlap = iou(proposed_box, current_box)

    if relative_area >= args.max_alt_area_ratio:
        return None
    if proposed_image_area_ratio < args.min_proposed_image_area_ratio:
        return None
    if proposed_aspect < args.min_aspect_ratio or proposed_aspect > args.max_aspect_ratio:
        return None
    if overlap < args.min_iou and not center_inside(proposed_box, current_box):
        return None

    alt_score = numeric_value(row, "qa_alt_score", 0.0)
    if alt_score < args.min_alt_score:
        return None

    current_image_area_ratio = current_area / image_area
    current_aspect = box_aspect(current_box)
    risk_score = numeric_value(row, "qa_risk_score", 0.0)
    size_gain = 1.0 - relative_area
    proposal_score = risk_score * 0.45 + size_gain * 35.0 + alt_score * 20.0 + min(overlap, 1.0) * 10.0

    return {
        "image_id": row.get("image_id", ""),
        "original_path": row.get("original_path", ""),
        "combined_path": row.get("combined_path", ""),
        "die_name": row.get("die_name", ""),
        "face_value": row.get("face_value", ""),
        "bbox_source": row.get("bbox_source", ""),
        "qa_priority": row.get("qa_priority", ""),
        "qa_risk_score": round(risk_score, 6),
        "qa_flags": row.get("qa_flags", ""),
        "current_bbox_x1": current_box[0],
        "current_bbox_y1": current_box[1],
        "current_bbox_x2": current_box[2],
        "current_bbox_y2": current_box[3],
        "proposed_bbox_x1": proposed_box[0],
        "proposed_bbox_y1": proposed_box[1],
        "proposed_bbox_x2": proposed_box[2],
        "proposed_bbox_y2": proposed_box[3],
        "current_area_px": current_area,
        "proposed_area_px": proposed_area,
        "proposed_area_ratio_vs_current": round(relative_area, 6),
        "current_image_area_ratio": round(current_image_area_ratio, 6),
        "proposed_image_area_ratio": round(proposed_image_area_ratio, 6),
        "current_aspect_ratio": round(current_aspect, 6),
        "proposed_aspect_ratio": round(proposed_aspect, 6),
        "qa_alt_score": round(alt_score, 6),
        "qa_alt_iou": round(overlap, 6),
        "proposal_score": round(proposal_score, 6),
        "proposal_reason": ";".join(loose_reasons),
    }


def draw_label(image: np.ndarray, text: str, xy: tuple[int, int], scale: float = 0.38) -> None:
    x, y = xy
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 1, cv2.LINE_AA)


def paste_panel(
    grid: np.ndarray,
    image: np.ndarray,
    box: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
    top_left: tuple[int, int],
    panel_size: int,
) -> None:
    panel_x, panel_y = top_left
    h, w = image.shape[:2]
    scale = min((panel_size - 10) / max(w, 1), (panel_size - 34) / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    xoff = panel_x + (panel_size - new_w) // 2
    yoff = panel_y + 24 + (panel_size - 34 - new_h) // 2
    grid[yoff : yoff + new_h, xoff : xoff + new_w] = resized

    clipped = clamp_box(box, w, h)
    scaled = tuple(int(round(v * scale)) for v in clipped)
    x1, y1, x2, y2 = scaled
    cv2.rectangle(grid, (xoff + x1, yoff + y1), (xoff + x2, yoff + y2), color, 2)
    draw_label(grid, label, (panel_x + 8, panel_y + 16), 0.38)


def make_grid(proposals: pd.DataFrame, output_path: Path, limit: int, panel_size: int, cols: int) -> None:
    if proposals.empty or limit <= 0:
        return

    sample = proposals.head(limit).reset_index(drop=True)
    tile_w = panel_size * 2
    tile_h = panel_size + 58
    rows_count = int(np.ceil(len(sample) / cols))
    grid = np.full((rows_count * tile_h, cols * tile_w, 3), 236, dtype=np.uint8)

    for idx, row in sample.iterrows():
        image_path = resolve_path(str(row["combined_path"]))
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        tile_r = idx // cols
        tile_c = idx % cols
        base_x = tile_c * tile_w
        base_y = tile_r * tile_h
        current = (
            int(row["current_bbox_x1"]),
            int(row["current_bbox_y1"]),
            int(row["current_bbox_x2"]),
            int(row["current_bbox_y2"]),
        )
        proposed = (
            int(row["proposed_bbox_x1"]),
            int(row["proposed_bbox_y1"]),
            int(row["proposed_bbox_x2"]),
            int(row["proposed_bbox_y2"]),
        )

        paste_panel(grid, image, current, "current", (0, 0, 230), (base_x, base_y), panel_size)
        paste_panel(grid, image, proposed, "proposed", (0, 180, 0), (base_x + panel_size, base_y), panel_size)

        title = f"{row['image_id']} ratio={float(row['proposed_area_ratio_vs_current']):.3f}"
        score = f"risk={float(row['qa_risk_score']):.1f} score={float(row['proposal_score']):.1f}"
        draw_label(grid, title[:58], (base_x + 8, base_y + panel_size + 34), 0.36)
        draw_label(grid, score[:58], (base_x + 8, base_y + panel_size + 52), 0.32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid)


def propose_refinements(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = [proposal for _, row in df.iterrows() if (proposal := proposal_for_row(row, args)) is not None]
    proposals = pd.DataFrame(rows, columns=PROPOSAL_COLUMNS)
    if proposals.empty:
        return proposals
    return proposals.sort_values(
        ["proposal_score", "qa_risk_score", "proposed_area_ratio_vs_current"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Propose automatic bbox refinements from QA alternate boxes. "
            "This script never edits data/bboxes/bboxes_reviewed.csv."
        )
    )
    parser.add_argument("--quality-csv", default=str(DEFAULT_QUALITY_CSV))
    parser.add_argument("--reviewed-csv", default=str(DEFAULT_REVIEWED_CSV))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--max-alt-area-ratio", type=float, default=0.55)
    parser.add_argument("--min-proposed-image-area-ratio", type=float, default=0.005)
    parser.add_argument("--min-aspect-ratio", type=float, default=0.25)
    parser.add_argument("--max-aspect-ratio", type=float, default=3.2)
    parser.add_argument("--min-alt-score", type=float, default=0.35)
    parser.add_argument("--min-iou", type=float, default=0.03)
    parser.add_argument("--current-large-area-threshold", type=float, default=0.32)
    parser.add_argument("--current-dominates-axis-threshold", type=float, default=0.78)
    parser.add_argument("--grid-limit", type=int, default=120)
    parser.add_argument("--panel-size", type=int, default=240)
    parser.add_argument("--cols", type=int, default=3)
    args = parser.parse_args()

    quality_csv = resolve_path(args.quality_csv)
    reviewed_csv = resolve_path(args.reviewed_csv)
    output_dir = resolve_path(args.output_dir)

    merged = load_inputs(quality_csv, reviewed_csv)
    proposals = propose_refinements(merged, args)

    output_dir.mkdir(parents=True, exist_ok=True)
    proposals_path = output_dir / "proposed_bbox_refinements.csv"
    grid_path = output_dir / f"current_vs_proposed_top{args.grid_limit}_grid.jpg"
    summary_path = output_dir / "summary.json"

    proposals.to_csv(proposals_path, index=False)
    make_grid(proposals, grid_path, args.grid_limit, args.panel_size, args.cols)

    manual_rows = int((merged["bbox_source"].str.lower() == "manual").sum())
    summary = {
        "quality_csv": str(quality_csv),
        "reviewed_csv": str(reviewed_csv),
        "output_dir": str(output_dir),
        "total_rows": int(len(merged)),
        "manual_rows_excluded": manual_rows,
        "non_manual_rows_considered": int(len(merged) - manual_rows),
        "proposal_count": int(len(proposals)),
        "thresholds": {
            "max_alt_area_ratio": args.max_alt_area_ratio,
            "min_proposed_image_area_ratio": args.min_proposed_image_area_ratio,
            "min_aspect_ratio": args.min_aspect_ratio,
            "max_aspect_ratio": args.max_aspect_ratio,
            "min_alt_score": args.min_alt_score,
            "min_iou": args.min_iou,
            "current_large_area_threshold": args.current_large_area_threshold,
            "current_dominates_axis_threshold": args.current_dominates_axis_threshold,
        },
        "outputs": [
            proposals_path.name,
            grid_path.name if not proposals.empty and args.grid_limit > 0 else None,
            summary_path.name,
        ],
        "note": "No changes are applied to bboxes_reviewed.csv.",
    }
    summary["outputs"] = [item for item in summary["outputs"] if item]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
