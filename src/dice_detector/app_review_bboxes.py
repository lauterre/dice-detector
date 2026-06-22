from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st


DEFAULT_BBOXES = Path("data/bboxes/bboxes.csv")
DEFAULT_QUALITY = Path("reports/dados480_bbox_review/dados480_bbox_quality.csv")
DEFAULT_OVERRIDES = Path("data/bboxes/manual_bbox_overrides.csv")
DEFAULT_REVIEWED = Path("data/bboxes/bboxes_reviewed.csv")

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
    return pd.read_csv(path)


def write_rows(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


@st.cache_data(show_spinner=False)
def load_base_data(bboxes_path: str, quality_path: str) -> pd.DataFrame:
    df = read_csv(Path(bboxes_path))
    if df.empty:
        return df

    quality = read_csv(Path(quality_path))
    if not quality.empty and "image_id" in quality.columns:
        keep = [
            col for col in [
                "image_id",
                "bbox_area_ratio",
                "bbox_aspect_ratio",
                "bbox_center_offset",
                "bbox_edge_margin",
                "bbox_review_flags",
            ]
            if col in quality.columns
        ]
        df = df.merge(quality[keep], on="image_id", how="left", suffixes=("", "_review"))

    for col in ["dataset_source", "source_label", "bbox_status", "bbox_review_flags"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    if "bbox_confidence" in df.columns:
        df["bbox_confidence"] = pd.to_numeric(df["bbox_confidence"], errors="coerce").fillna(0.0)
    return df


def load_overrides(path: Path) -> pd.DataFrame:
    df = read_csv(path)
    if df.empty:
        return pd.DataFrame(columns=OVERRIDE_FIELDS)
    return df


def override_map(overrides: pd.DataFrame) -> dict[str, dict[str, object]]:
    if overrides.empty:
        return {}
    latest = overrides.drop_duplicates("image_id", keep="last")
    return {str(row["image_id"]): row.to_dict() for _, row in latest.iterrows()}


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


def save_reviewed_dataset(df: pd.DataFrame, overrides: pd.DataFrame, output_path: Path) -> None:
    reviewed = apply_overrides(df, overrides)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reviewed.to_csv(output_path, index=False)


def effective_box(row: pd.Series, overrides: dict[str, dict[str, object]]) -> tuple[int, int, int, int, bool]:
    image_id = str(row["image_id"])
    source = overrides.get(image_id, row.to_dict())
    return (
        int(float(source["bbox_x1"])),
        int(float(source["bbox_y1"])),
        int(float(source["bbox_x2"])),
        int(float(source["bbox_y2"])),
        image_id in overrides,
    )


def clamp_box(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(width - 1, int(x1)))
    y1 = max(0, min(height - 1, int(y1)))
    x2 = max(x1 + 1, min(width, int(x2)))
    y2 = max(y1 + 1, min(height, int(y2)))
    return x1, y1, x2, y2


def draw_bbox(image_path: Path, box: tuple[int, int, int, int], color: tuple[int, int, int]) -> np.ndarray | None:
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        return None
    x1, y1, x2, y2 = box
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 3)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def append_or_replace_override(path: Path, new_row: dict[str, object]) -> pd.DataFrame:
    current = load_overrides(path)
    if not current.empty:
        current = current[current["image_id"].astype(str) != str(new_row["image_id"])]
    updated = pd.concat([current, pd.DataFrame([new_row])], ignore_index=True)
    write_rows(path, updated.to_dict("records"), OVERRIDE_FIELDS)
    return updated


def remove_override(path: Path, image_id: str) -> pd.DataFrame:
    current = load_overrides(path)
    if current.empty:
        return current
    updated = current[current["image_id"].astype(str) != str(image_id)]
    write_rows(path, updated.to_dict("records"), OVERRIDE_FIELDS)
    return updated


def filter_rows(df: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    reviewed_ids = set(overrides["image_id"].astype(str)) if not overrides.empty else set()
    out["is_reviewed"] = out["image_id"].astype(str).isin(reviewed_ids)

    st.sidebar.header("Filtros")
    sources = ["Todas"] + sorted(x for x in out["dataset_source"].dropna().astype(str).unique() if x)
    source = st.sidebar.selectbox("Fuente", sources, index=0)
    if source != "Todas":
        out = out[out["dataset_source"] == source]

    statuses = ["Todos"] + sorted(x for x in out["bbox_status"].dropna().astype(str).unique() if x)
    default_status_idx = statuses.index("low_confidence") if "low_confidence" in statuses else 0
    status = st.sidebar.selectbox("BBox status", statuses, index=default_status_idx)
    if status != "Todos":
        out = out[out["bbox_status"] == status]

    labels = ["Todas"] + sorted(x for x in out["source_label"].dropna().astype(str).unique() if x)
    label = st.sidebar.selectbox("Clase", labels)
    if label != "Todas":
        out = out[out["source_label"] == label]

    review_mode = st.sidebar.radio("Revision", ["Pendientes", "Revisadas", "Todas"], horizontal=True)
    if review_mode == "Pendientes":
        out = out[~out["is_reviewed"]]
    elif review_mode == "Revisadas":
        out = out[out["is_reviewed"]]

    flag_query = st.sidebar.text_input("Buscar flag", "")
    if flag_query:
        out = out[out["bbox_review_flags"].str.contains(flag_query, case=False, na=False)]

    sort_mode = st.sidebar.selectbox(
        "Orden",
        ["Dudosas primero", "Confianza ascendente", "Por image_id", "Aleatorio estable"],
    )
    if sort_mode == "Dudosas primero":
        out = out.assign(
            _flagged=(out["bbox_review_flags"].fillna("") != "").astype(int),
            _grabcut=out["bbox_status"].isin(["low_confidence", "auto_grabcut"]).astype(int),
        ).sort_values(["_grabcut", "_flagged", "bbox_confidence"], ascending=[False, False, True])
    elif sort_mode == "Confianza ascendente":
        out = out.sort_values("bbox_confidence", ascending=True)
    elif sort_mode == "Por image_id":
        out = out.sort_values("image_id")
    else:
        out = out.sample(frac=1.0, random_state=42)

    return out.reset_index(drop=True)


def main() -> None:
    st.set_page_config(page_title="Revision de bounding boxes", layout="wide")
    st.title("Revision manual de bounding boxes")

    bboxes_path = Path(st.sidebar.text_input("BBoxes CSV", str(DEFAULT_BBOXES)))
    quality_path = Path(st.sidebar.text_input("Quality CSV", str(DEFAULT_QUALITY)))
    overrides_path = Path(st.sidebar.text_input("Overrides CSV", str(DEFAULT_OVERRIDES)))
    reviewed_path = Path(st.sidebar.text_input("Reviewed output CSV", str(DEFAULT_REVIEWED)))
    reviewer = st.sidebar.text_input("Reviewer", "manual")

    df = load_base_data(str(bboxes_path), str(quality_path))
    if df.empty:
        st.error(f"No pude cargar {bboxes_path}")
        st.stop()

    overrides = load_overrides(overrides_path)
    filtered = filter_rows(df, overrides)
    if filtered.empty:
        st.info("No hay imagenes para esos filtros.")
        st.stop()

    if "review_index" not in st.session_state:
        st.session_state.review_index = 0
    st.session_state.review_index = max(0, min(st.session_state.review_index, len(filtered) - 1))

    top_cols = st.columns([1, 1, 2, 2])
    if top_cols[0].button("Anterior", use_container_width=True):
        st.session_state.review_index = max(0, st.session_state.review_index - 1)
        st.rerun()
    if top_cols[1].button("Siguiente", use_container_width=True):
        st.session_state.review_index = min(len(filtered) - 1, st.session_state.review_index + 1)
        st.rerun()
    jump = top_cols[2].number_input("Indice filtrado", min_value=0, max_value=len(filtered) - 1, value=st.session_state.review_index)
    if int(jump) != st.session_state.review_index:
        st.session_state.review_index = int(jump)
        st.rerun()
    top_cols[3].metric("Imagenes filtradas", len(filtered))

    row = filtered.iloc[st.session_state.review_index]
    overrides_by_id = override_map(overrides)
    x1, y1, x2, y2, has_override = effective_box(row, overrides_by_id)
    width = int(float(row["width"]))
    height = int(float(row["height"]))

    st.caption(
        f"{row['image_id']} | {row.get('source_label', '')} | {row.get('dataset_source', '')} | "
        f"status={row.get('bbox_status', '')} | conf={float(row.get('bbox_confidence', 0)):.3f} | "
        f"override={'si' if has_override else 'no'}"
    )

    image_col, edit_col = st.columns([2, 1])
    with edit_col:
        st.subheader("Caja")
        with st.form("bbox_form"):
            x1_in = st.number_input("x1", 0, width - 1, x1)
            y1_in = st.number_input("y1", 0, height - 1, y1)
            x2_in = st.number_input("x2", 1, width, x2)
            y2_in = st.number_input("y2", 1, height, y2)
            status_choice = st.selectbox("Estado manual", ["ok", "corrected", "bad_bbox", "uncertain"])
            note = st.text_area("Nota", value="")
            submitted = st.form_submit_button("Guardar revision", use_container_width=True)

        x1_new, y1_new, x2_new, y2_new = clamp_box(int(x1_in), int(y1_in), int(x2_in), int(y2_in), width, height)

        quick_cols = st.columns(2)
        mark_ok = quick_cols[0].button("Marcar OK", use_container_width=True)
        reset_auto = quick_cols[1].button("Quitar override", use_container_width=True)

        if submitted or mark_ok:
            manual_status = "ok" if mark_ok else status_choice
            override_row = {
                "image_id": row["image_id"],
                "combined_path": row["combined_path"],
                "bbox_x1": x1_new,
                "bbox_y1": y1_new,
                "bbox_x2": x2_new,
                "bbox_y2": y2_new,
                "manual_review_status": manual_status,
                "manual_note": note,
                "reviewed_at": datetime.now().isoformat(timespec="seconds"),
                "reviewer": reviewer,
                "original_bbox_status": row.get("bbox_status", ""),
                "original_bbox_confidence": row.get("bbox_confidence", ""),
            }
            overrides = append_or_replace_override(overrides_path, override_row)
            save_reviewed_dataset(df, overrides, reviewed_path)
            st.success(f"Guardado en {overrides_path} y actualizado {reviewed_path}")
            st.session_state.review_index = min(len(filtered) - 1, st.session_state.review_index + 1)
            st.rerun()

        if reset_auto:
            overrides = remove_override(overrides_path, str(row["image_id"]))
            save_reviewed_dataset(df, overrides, reviewed_path)
            st.success("Override eliminado.")
            st.rerun()

        st.subheader("Metadata")
        st.json(
            {
                "combined_path": row.get("combined_path", ""),
                "bbox_review_flags": row.get("bbox_review_flags", ""),
                "bbox_area_ratio": row.get("bbox_area_ratio", ""),
                "bbox_center_offset": row.get("bbox_center_offset", ""),
                "visual_batch_id": row.get("visual_batch_id", ""),
            }
        )

    with image_col:
        box = clamp_box(x1_new, y1_new, x2_new, y2_new, width, height)
        color = (0, 180, 0) if has_override else (0, 0, 255)
        drawn = draw_bbox(Path(row["combined_path"]), box, color)
        if drawn is None:
            st.error(f"No pude abrir {row['combined_path']}")
        else:
            st.image(drawn, use_container_width=True)

    st.divider()
    st.write(
        f"Overrides guardados: {len(overrides)}. "
        f"El archivo revisado para entrenamiento es `{reviewed_path}`."
    )


if __name__ == "__main__":
    main()
