"""Mobile photo demo. Uses the project's unchanged inference pipeline."""
from __future__ import annotations

import io
import sys
import threading
import warnings
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from dice_detector.infer import DicePredictor

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def read_photo(data: bytes) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise ValueError('La foto supera los 10 MB. Elegí una imagen más pequeña.')
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as original:
            if original.width * original.height > MAX_PIXELS:
                raise ValueError('La foto supera los 20 megapíxeles. Reducí su resolución.')
            return ImageOps.exif_transpose(original).convert('RGB')


@st.cache_resource(show_spinner='Cargando el modelo final…')
def load_model():
    torch.set_num_threads(2)
    return DicePredictor(ROOT / 'checkpoint.pt', device='cpu'), threading.Lock()


def annotate(image: Image.Image, prediction: dict) -> Image.Image:
    result = image.copy()
    ImageDraw.Draw(result).rectangle(
        tuple(prediction['bbox']), outline='#00ff75',
        width=max(3, round(min(image.size) / 150)),
    )
    return result


def main():
    st.set_page_config(page_title='Detector de dados', page_icon='🎲', layout='centered')
    st.title('Detector de dados')
    st.write('Sacá una foto de un dado o elegí una imagen de tu celular.')
    st.caption('Proyecto de Aprendizaje Profundo · Lautaro Terreno')
    st.info('Un dado principal por foto. Tipos: d4, d6, d8, d10, d12 y d20. Procurá que los números se vean con claridad.')
    mode = st.radio('Entrada', ['Subir foto', 'Usar cámara'], horizontal=True)
    if mode == 'Subir foto':
        upload = st.file_uploader('Foto del dado', type=['jpg', 'jpeg', 'png', 'webp'], help='Hasta 10 MB y 20 megapíxeles. Si tu teléfono usa HEIC, exportá la foto a JPG.')
    else:
        upload = st.camera_input('Tomar foto')
        st.caption('Si la cámara no abre, permití su uso en el navegador o elegí «Subir foto».')
    st.caption('La foto se envía al servidor para analizarla. Esta app no la guarda en archivos ni en una base de datos. No subas información personal.')
    if upload is not None:
        try:
            photo = read_photo(upload.getvalue())
        except (ValueError, UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            st.error(str(exc) if isinstance(exc, ValueError) else 'No pude abrir la foto. Probá con un JPG o PNG de menor tamaño.')
            return
        st.image(photo, caption='Foto a analizar', width='stretch')
        if st.button('Analizar dado', type='primary', width='stretch'):
            try:
                predictor, lock = load_model()
                with st.spinner('Analizando…'), lock:
                    prediction = predictor.predict_array(np.asarray(photo))
            except Exception:
                st.error('No se pudo completar la predicción. Probá nuevamente en unos instantes.')
                return
            st.subheader(f"{prediction['die_type']} · Resultado: {prediction['face_value']}")
            st.image(annotate(photo, prediction), caption='Caja propuesta por el modelo', width='stretch')
            st.caption(f"Score conjunto: {prediction['score']:.3f}. Combina objectness y probabilidad de clase; no es un porcentaje de certeza.")
    with st.expander('Sobre el modelo y sus límites'):
        st.write('Es el checkpoint final del informe, seleccionado en la época 117. La red se entrenó desde cero y propone una sola caja y una clase combinada de tipo y resultado.')
        st.write('En test alcanzó 43,83 % de acierto completo (clase correcta e IoU ≥ 0,50). Puede equivocarse, especialmente con d4, diseños nuevos o fotos diferentes a las de entrenamiento.')
        st.write('Siempre propone una salida, incluso si no hay un dado. Esta demo no mide IoU en tus fotos porque no tienen una caja de referencia anotada.')


if __name__ == '__main__':
    main()
