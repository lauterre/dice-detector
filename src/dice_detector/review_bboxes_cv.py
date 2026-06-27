from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


OVERRIDE_FIELDS = [
    "image_id",
    "combined_path",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "manual_review_status",
    "manual_note",
    "reviewed_at",
    "reviewer",
    "original_bbox_status",
    "original_bbox_confidence",
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def load_data(bboxes_path: Path, quality_path: Path) -> pd.DataFrame:
    df = read_csv(bboxes_path)
    if df.empty:
        raise FileNotFoundError(f"No rows found in {bboxes_path}")

    quality = read_csv(quality_path)
    if not quality.empty and "image_id" in quality.columns:
        # Reviewed bbox files can already include QA columns from a previous run.
        # Drop them before merging the current QA report to avoid duplicate
        # suffix chains such as bbox_area_ratio_review_review.
        stale_quality_cols = [
            col
            for col in df.columns
            if col
            in {
                "bbox_area_ratio",
                "bbox_aspect_ratio",
                "bbox_center_offset",
                "bbox_edge_margin",
                "bbox_review_flags",
                "qa_risk_score",
                "qa_priority",
                "qa_flags",
            }
            or col.endswith("_review")
        ]
        if stale_quality_cols:
            df = df.drop(columns=stale_quality_cols)
        keep = [
            col for col in [
                "image_id",
                "bbox_area_ratio",
                "bbox_aspect_ratio",
                "bbox_center_offset",
                "bbox_edge_margin",
                "bbox_review_flags",
                "qa_risk_score",
                "qa_priority",
                "qa_flags",
            ]
            if col in quality.columns
        ]
        df = df.merge(quality[keep], on="image_id", how="left", suffixes=("", "_review"))

    for col in ["dataset_source", "source_label", "bbox_status", "bbox_review_flags", "qa_priority", "qa_flags"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    if "qa_risk_score" not in df.columns:
        df["qa_risk_score"] = ""
    df["bbox_confidence"] = pd.to_numeric(df["bbox_confidence"], errors="coerce").fillna(0.0)
    return df


def load_overrides(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=OVERRIDE_FIELDS)
    return pd.read_csv(path)


def override_map(overrides: pd.DataFrame) -> dict[str, dict[str, object]]:
    if overrides.empty:
        return {}
    latest = overrides.drop_duplicates("image_id", keep="last")
    return {str(row["image_id"]): row.to_dict() for _, row in latest.iterrows()}


def load_proposal_map(path: Path | None) -> dict[str, tuple[int, int, int, int]]:
    if path is None or not str(path):
        return {}
    if not path.exists():
        raise FileNotFoundError(path)
    proposals = pd.read_csv(path, low_memory=False)
    required = [
        "image_id",
        "proposed_bbox_x1",
        "proposed_bbox_y1",
        "proposed_bbox_x2",
        "proposed_bbox_y2",
    ]
    missing = [col for col in required if col not in proposals.columns]
    if missing:
        raise ValueError(f"{path} is missing required proposal columns: {', '.join(missing)}")
    latest = proposals.drop_duplicates("image_id", keep="last")
    out: dict[str, tuple[int, int, int, int]] = {}
    for _, row in latest.iterrows():
        out[str(row["image_id"])] = (
            int(float(row["proposed_bbox_x1"])),
            int(float(row["proposed_bbox_y1"])),
            int(float(row["proposed_bbox_x2"])),
            int(float(row["proposed_bbox_y2"])),
        )
    return out


def append_or_replace_override(path: Path, overrides: pd.DataFrame, row: dict[str, object]) -> pd.DataFrame:
    if not overrides.empty:
        overrides = overrides[overrides["image_id"].astype(str) != str(row["image_id"])]
    updated = pd.concat([overrides, pd.DataFrame([row])], ignore_index=True)
    write_csv(path, updated.to_dict("records"), OVERRIDE_FIELDS)
    return updated


def remove_override(path: Path, overrides: pd.DataFrame, image_id: str) -> pd.DataFrame:
    if overrides.empty:
        return overrides
    updated = overrides[overrides["image_id"].astype(str) != image_id]
    write_csv(path, updated.to_dict("records"), OVERRIDE_FIELDS)
    return updated


def apply_overrides(df: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["manual_review_status"] = ""
    out["manual_note"] = ""
    out["reviewed_at"] = ""
    out["reviewer"] = ""
    out["bbox_source"] = "auto"

    for image_id, override in override_map(overrides).items():
        idx = out.index[out["image_id"].astype(str) == image_id]
        if len(idx) == 0:
            continue
        i = idx[0]
        for col in ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]:
            out.at[i, col] = int(float(override[col]))
        out.at[i, "manual_review_status"] = override.get("manual_review_status", "")
        out.at[i, "manual_note"] = override.get("manual_note", "")
        out.at[i, "reviewed_at"] = override.get("reviewed_at", "")
        out.at[i, "reviewer"] = override.get("reviewer", "")
        out.at[i, "bbox_source"] = "manual"

    width = pd.to_numeric(out["width"], errors="coerce")
    height = pd.to_numeric(out["height"], errors="coerce")
    x1 = pd.to_numeric(out["bbox_x1"], errors="coerce")
    y1 = pd.to_numeric(out["bbox_y1"], errors="coerce")
    x2 = pd.to_numeric(out["bbox_x2"], errors="coerce")
    y2 = pd.to_numeric(out["bbox_y2"], errors="coerce")
    out["bbox_cx_norm"] = ((x1 + x2) / 2.0) / width
    out["bbox_cy_norm"] = ((y1 + y2) / 2.0) / height
    out["bbox_w_norm"] = (x2 - x1) / width
    out["bbox_h_norm"] = (y2 - y1) / height
    return out


def save_reviewed(df: pd.DataFrame, overrides: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    apply_overrides(df, overrides).to_csv(output_path, index=False)


def int_box(source: pd.Series | dict[str, object]) -> tuple[int, int, int, int]:
    return (
        int(float(source["bbox_x1"])),
        int(float(source["bbox_y1"])),
        int(float(source["bbox_x2"])),
        int(float(source["bbox_y2"])),
    )


def clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, int(x1)))
    y1 = max(0, min(height - 1, int(y1)))
    x2 = max(x1 + 1, min(width, int(x2)))
    y2 = max(y1 + 1, min(height, int(y2)))
    return x1, y1, x2, y2


def scale_image(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = min(max_side / max(w, h), 1.5)
    if abs(scale - 1.0) < 1e-6:
        return image.copy(), 1.0
    resized = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return resized, scale


def read_ids_file(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".csv":
        table = pd.read_csv(path, low_memory=False)
        if "image_id" not in table.columns:
            raise ValueError(f"{path} must contain an image_id column.")
        return [str(value) for value in table["image_id"].dropna().tolist()]
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def filter_rows(df: pd.DataFrame, args: argparse.Namespace, reviewed_ids: set[str]) -> pd.DataFrame:
    out = df.copy()
    ids_order: dict[str, int] | None = None
    if args.ids_file:
        ids = read_ids_file(Path(args.ids_file))
        ids_order = {image_id: idx for idx, image_id in enumerate(ids)}
        out = out[out["image_id"].astype(str).isin(ids_order)]
    if args.source != "all":
        out = out[out["dataset_source"] == args.source]
    if args.status != "all":
        out = out[out["bbox_status"] == args.status]
    if args.label != "all":
        out = out[out["source_label"] == args.label]
    if args.pending_only:
        out = out[~out["image_id"].astype(str).isin(reviewed_ids)]
    if args.only_doubtful:
        flags = out["bbox_review_flags"].fillna("") != ""
        statuses = out["bbox_status"].isin(["low_confidence", "auto_grabcut"])
        low_conf = out["bbox_confidence"] < args.low_conf_threshold
        out = out[flags | statuses | low_conf]

    out = out.assign(
        _has_flags=((out["bbox_review_flags"].fillna("") != "") | (out["qa_flags"].fillna("") != "")).astype(int),
        _bad_status=out["bbox_status"].isin(["low_confidence", "auto_grabcut"]).astype(int),
    )
    if ids_order is not None:
        out["_ids_file_order"] = out["image_id"].astype(str).map(ids_order)
        out = out.sort_values("_ids_file_order")
    else:
        out = out.sort_values(["_bad_status", "_has_flags", "bbox_confidence"], ascending=[False, False, True])
    return out.reset_index(drop=True)


@dataclass
class EditorState:
    rows: pd.DataFrame
    all_rows: pd.DataFrame
    overrides: pd.DataFrame
    proposals: dict[str, tuple[int, int, int, int]]
    overrides_path: Path
    reviewed_output: Path
    reviewer: str
    max_side: int
    save_reviewed_each_action: bool
    index: int = 0
    box: tuple[int, int, int, int] | None = None
    drawing: bool = False
    start_xy: tuple[int, int] | None = None
    scale: float = 1.0
    image: np.ndarray | None = None
    message: str = ""

    def current_row(self) -> pd.Series:
        return self.rows.iloc[self.index]

    def current_auto_box(self) -> tuple[int, int, int, int]:
        return int_box(self.current_row())

    def current_proposal_box(self) -> tuple[int, int, int, int] | None:
        row = self.current_row()
        return self.proposals.get(str(row["image_id"]))

    def current_box(self) -> tuple[int, int, int, int]:
        if self.box is not None:
            return self.box
        row = self.current_row()
        current_override = override_map(self.overrides).get(str(row["image_id"]))
        if current_override:
            return int_box(current_override)
        current_proposal = self.current_proposal_box()
        return current_proposal if current_proposal else int_box(row)

    def load_current_image(self) -> bool:
        row = self.current_row()
        self.image = cv2.imread(str(row["combined_path"]))
        # Clear any in-progress/manual box from the previous image before
        # resolving the current row's automatic box or saved override.
        self.box = None
        self.drawing = False
        self.start_xy = None
        self.box = self.current_box()
        if self.image is None:
            self.message = f"Cannot read {row['combined_path']}"
            return False
        return True

    def save(self, status: str) -> None:
        row = self.current_row()
        h, w = self.image.shape[:2] if self.image is not None else (int(row["height"]), int(row["width"]))
        box = clamp_box(self.current_box(), w, h)
        override = {
            "image_id": row["image_id"],
            "combined_path": row["combined_path"],
            "bbox_x1": box[0],
            "bbox_y1": box[1],
            "bbox_x2": box[2],
            "bbox_y2": box[3],
            "manual_review_status": status,
            "manual_note": "",
            "reviewed_at": datetime.now().isoformat(timespec="seconds"),
            "reviewer": self.reviewer,
            "original_bbox_status": row.get("bbox_status", ""),
            "original_bbox_confidence": row.get("bbox_confidence", ""),
        }
        self.overrides = append_or_replace_override(self.overrides_path, self.overrides, override)
        if self.save_reviewed_each_action:
            save_reviewed(self.all_rows, self.overrides, self.reviewed_output)
        self.message = f"Saved {status}: {row['image_id']}"

    def remove_current_override(self) -> None:
        row = self.current_row()
        self.overrides = remove_override(self.overrides_path, self.overrides, str(row["image_id"]))
        if self.save_reviewed_each_action:
            save_reviewed(self.all_rows, self.overrides, self.reviewed_output)
        self.box = int_box(row)
        self.message = f"Removed override: {row['image_id']}"

    def next(self) -> None:
        self.index = min(len(self.rows) - 1, self.index + 1)
        self.load_current_image()

    def previous(self) -> None:
        self.index = max(0, self.index - 1)
        self.load_current_image()


def render(state: EditorState) -> np.ndarray:
    if state.image is None:
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(canvas, state.message, (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return canvas

    display, state.scale = scale_image(state.image, state.max_side)
    row = state.current_row()
    auto_box = tuple(int(round(v * state.scale)) for v in state.current_auto_box())
    current_box = tuple(int(round(v * state.scale)) for v in state.current_box())
    has_proposal = state.current_proposal_box() is not None

    cv2.rectangle(display, (auto_box[0], auto_box[1]), (auto_box[2], auto_box[3]), (0, 0, 255), 1)
    cv2.rectangle(display, (current_box[0], current_box[1]), (current_box[2], current_box[3]), (0, 220, 0), 2)

    text_bg = display.copy()
    cv2.rectangle(text_bg, (0, 0), (display.shape[1], 92), (0, 0, 0), -1)
    display = cv2.addWeighted(text_bg, 0.45, display, 0.55, 0)

    title = (
        f"{state.index + 1}/{len(state.rows)} {row['image_id']} {row.get('source_label', '')} "
        f"{row.get('dataset_source', '')} status={row.get('bbox_status', '')} "
        f"conf={float(row.get('bbox_confidence', 0)):.3f} proposal={'yes' if has_proposal else 'no'}"
    )
    flags = f"flags={row.get('bbox_review_flags', '')} qa={row.get('qa_risk_score', '')}:{row.get('qa_flags', '')} msg={state.message}"
    help_text = "Drag: nueva bbox | o OK | s corregida | b mala | u dudosa | r reset | d borrar override | n/p nav | q salir"
    cv2.putText(display, title[:130], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(display, flags[:140], (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(display, help_text, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    return display


def mouse_callback(event: int, x: int, y: int, _flags: int, state: EditorState) -> None:
    if state.image is None:
        return
    h, w = state.image.shape[:2]
    img_x = int(round(x / state.scale))
    img_y = int(round(y / state.scale))
    img_x = max(0, min(w - 1, img_x))
    img_y = max(0, min(h - 1, img_y))

    if event == cv2.EVENT_LBUTTONDOWN:
        state.drawing = True
        state.start_xy = (img_x, img_y)
        state.box = (img_x, img_y, min(w, img_x + 1), min(h, img_y + 1))
    elif event == cv2.EVENT_MOUSEMOVE and state.drawing and state.start_xy is not None:
        sx, sy = state.start_xy
        state.box = clamp_box((min(sx, img_x), min(sy, img_y), max(sx, img_x), max(sy, img_y)), w, h)
    elif event == cv2.EVENT_LBUTTONUP and state.drawing and state.start_xy is not None:
        sx, sy = state.start_xy
        state.box = clamp_box((min(sx, img_x), min(sy, img_y), max(sx, img_x), max(sy, img_y)), w, h)
        state.drawing = False
        state.start_xy = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual OpenCV bbox reviewer.")
    parser.add_argument("--bboxes", default="data/bboxes/bboxes_reviewed.csv")
    parser.add_argument("--quality", default="reports/global_bbox_qa/bbox_quality_all.csv")
    parser.add_argument("--overrides", default="data/bboxes/manual_bbox_overrides.csv")
    parser.add_argument("--reviewed-output", default="data/bboxes/bboxes_reviewed.csv")
    parser.add_argument("--ids-file", default="", help="TXT or CSV with image_id values to review in order.")
    parser.add_argument(
        "--proposal-csv",
        default="",
        help="Optional CSV with proposed_bbox_* columns. Green box starts from the proposal when no override exists.",
    )
    parser.add_argument("--source", default="all", help="all, dados480, original_video_frames")
    parser.add_argument("--status", default="all", help="all, low_confidence, auto_grabcut, auto")
    parser.add_argument("--label", default="all", help="Example: d20_13")
    parser.add_argument("--only-doubtful", action="store_true")
    parser.add_argument("--pending-only", action="store_true")
    parser.add_argument("--low-conf-threshold", type=float, default=0.55)
    parser.add_argument("--reviewer", default="manual")
    parser.add_argument("--max-side", type=int, default=900)
    parser.add_argument(
        "--save-reviewed-each-action",
        action="store_true",
        help="Rewrite bboxes_reviewed.csv after every save. Slower, but keeps the full reviewed CSV current if the app is killed.",
    )
    args = parser.parse_args()

    all_rows = load_data(Path(args.bboxes), Path(args.quality))
    overrides = load_overrides(Path(args.overrides))
    proposals = load_proposal_map(Path(args.proposal_csv)) if args.proposal_csv else {}
    reviewed_ids = set(overrides["image_id"].astype(str)) if not overrides.empty else set()
    rows = filter_rows(all_rows, args, reviewed_ids)
    if rows.empty:
        print("No rows match the selected filters.")
        return

    state = EditorState(
        rows=rows,
        all_rows=all_rows,
        overrides=overrides,
        proposals=proposals,
        overrides_path=Path(args.overrides),
        reviewed_output=Path(args.reviewed_output),
        reviewer=args.reviewer,
        max_side=args.max_side,
        save_reviewed_each_action=args.save_reviewed_each_action,
    )
    state.load_current_image()

    window = "bbox-review"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, mouse_callback, state)

    while True:
        cv2.imshow(window, render(state))
        key = cv2.waitKey(30) & 0xFF
        if key == 255:
            continue
        if key in (ord("q"), 27):
            break
        if key in (ord("n"), ord(" "), 83):
            state.next()
        elif key in (ord("p"), 81):
            state.previous()
        elif key == ord("o"):
            state.save("ok")
            state.next()
        elif key == ord("s"):
            state.save("corrected")
            state.next()
        elif key == ord("b"):
            state.save("bad_bbox")
            state.next()
        elif key == ord("u"):
            state.save("uncertain")
            state.next()
        elif key == ord("r"):
            state.box = state.current_auto_box()
            state.message = "Reset to automatic bbox in memory. Press s/o to save."
        elif key == ord("d"):
            state.remove_current_override()

    cv2.destroyAllWindows()
    save_reviewed(state.all_rows, state.overrides, state.reviewed_output)
    print(f"Overrides: {state.overrides_path}")
    print(f"Reviewed output: {state.reviewed_output}")


if __name__ == "__main__":
    main()
