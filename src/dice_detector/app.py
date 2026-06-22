from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from dice_detector.infer import DicePredictor, draw_prediction


st.set_page_config(page_title="Detector de Dados", layout="wide")
st.title("Detector de Dados")

checkpoint = st.sidebar.text_input("Checkpoint", "runs/yolo_like_scratch/best.pt")
mode = st.sidebar.radio("Entrada", ["Imagen", "Video"], horizontal=True)

if not Path(checkpoint).exists():
    st.warning("Entrena el modelo o selecciona un checkpoint válido.")
    st.stop()

predictor = DicePredictor(checkpoint)

if mode == "Imagen":
    upload = st.file_uploader("Imagen", type=["jpg", "jpeg", "png"])
    if upload is not None:
        image = np.array(Image.open(upload).convert("RGB"))
        pred = predictor.predict_array(image)
        out = draw_prediction(image, pred)
        col1, col2 = st.columns(2)
        col1.image(image, caption="Original", use_container_width=True)
        col2.image(out, caption=f"{pred['class_name']} ({pred['score']:.2f})", use_container_width=True)
        st.json(pred)
else:
    upload = st.file_uploader("Video", type=["mp4", "avi", "mov"])
    if upload is not None:
        temp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(upload.name).suffix)
        temp.write(upload.read())
        temp.close()
        cap = cv2.VideoCapture(temp.name)
        frame_slot = st.empty()
        info_slot = st.empty()
        frame_count = 0
        while cap.isOpened() and frame_count < 500:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_count += 1
            if frame_count % 2:
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pred = predictor.predict_array(frame_rgb)
            out = draw_prediction(frame_rgb, pred)
            frame_slot.image(out, use_container_width=True)
            info_slot.write(f"{pred['class_name']} score={pred['score']:.2f}")
        cap.release()
