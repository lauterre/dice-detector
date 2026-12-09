"""Photo and live-camera demo using the unchanged final inference pipeline."""
from __future__ import annotations

import io
import base64
import html
import os
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import av
import cv2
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


def photo_html(image: Image.Image, caption: str) -> str:
    """Inline preview avoids a separate /media request to temporary server storage.

    Resize only the displayed copy, never the image used for model inference.
    Nothing is written to disk or placed in a shared image cache.
    """
    preview = image.copy()
    preview.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format='PNG')
    encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
    safe_caption = html.escape(caption, quote=True)
    return (
        '<figure style="margin:0 0 1rem 0">'
        f'<img src="data:image/png;base64,{encoded}" alt="{safe_caption}" '
        f'width="{preview.width}" height="{preview.height}" '
        'style="display:block;width:100%;height:auto;border-radius:8px">'
        f'<figcaption style="text-align:center;margin-top:0.5rem">{safe_caption}</figcaption>'
        '</figure>'
    )


def show_photo(image: Image.Image, caption: str):
    st.markdown(photo_html(image, caption), unsafe_allow_html=True)


class LiveDetector:
    """Per-session callback. No Streamlit calls or image persistence in this thread."""
    def __init__(self, predictor, model_lock, interval=0.2):
        self.predictor = predictor
        self.model_lock = model_lock
        self.interval = interval
        self.next_update = 0.0
        self.last_output = None
        self.state_lock = threading.Lock()

    def reset(self):
        with self.state_lock:
            self.last_output = None
            self.next_update = 0.0

    def __call__(self, frame):
        with self.state_lock:
            image = frame.to_ndarray(format='rgb24')
            # Bound work even when a browser ignores requested capture dimensions.
            h, w = image.shape[:2]
            if max(h, w) > 640:
                scale = 640 / max(h, w)
                image = cv2.resize(image, (round(w * scale), round(h * scale)))
            now = time.monotonic()
            if (now < self.next_update and self.last_output is not None
                    and self.last_output.shape == image.shape):
                # Repeat the matching annotated image, never paste an old box
                # onto a new image. This is not temporal tracking.
                output = self.last_output
            elif self.model_lock.acquire(blocking=False):
                try:
                    prediction = self.predictor.predict_array(image)
                    output = np.array(annotate(Image.fromarray(image), prediction))
                    label = f"{prediction['die_type']}  valor {prediction['face_value']}  score {prediction['score']:.2f}"
                    cv2.rectangle(output, (0, 0), (output.shape[1], 32), (15, 25, 35), -1)
                    cv2.putText(output, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                    self.last_output = output
                except Exception:
                    self.last_output = None
                    output = image.copy()
                    cv2.putText(output, 'No se pudo analizar. Detene y reinicia.', (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 80, 80), 1)
                finally:
                    self.next_update = time.monotonic() + self.interval
                    self.model_lock.release()
            else:
                output = image.copy()
                cv2.putText(output, 'Servidor ocupado. Esperando...', (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 60), 1)
            result = av.VideoFrame.from_ndarray(output, format='rgb24')
            result.pts = frame.pts
            if frame.time_base is not None:
                result.time_base = frame.time_base
            return result


def live_camera():
    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    st.caption('Video experimental. Presioná START y permití el acceso a la cámara. STOP corta la transmisión. No se solicita micrófono.')
    st.caption('Las imágenes viajan al servidor para analizarlas. La app no graba el video ni guarda fotos en archivos.')
    # Access secrets to load top-level values into the environment, if configured.
    try:
        st.secrets.to_dict()
    except FileNotFoundError:
        pass
    has_turn = bool(os.environ.get('CLOUDFLARE_TURN_KEY_ID') and os.environ.get('CLOUDFLARE_TURN_KEY_API_TOKEN'))
    if not has_turn:
        st.warning('Conexión directa sin TURN: puede fallar en datos móviles, redes de la facultad o en el alojamiento. Si no conecta, usá fotos y avisá al responsable de la demo.')
    try:
        predictor, lock = load_model()
    except Exception:
        st.error('No pude cargar el modelo. Probá nuevamente en unos instantes.')
        return
    if 'live_detector' not in st.session_state:
        st.session_state.live_detector = LiveDetector(predictor, lock)
    detector = st.session_state.live_detector
    try:
        webrtc_streamer(
            key='dice-live', mode=WebRtcMode.SENDRECV,
            # None enables short-lived Cloudflare TURN credentials on the server.
            rtc_configuration=None if has_turn else {
                'iceServers': [{'urls': ['stun:stun.l.google.com:19302']}],
            },
            media_stream_constraints={'video': {
                'facingMode': {'ideal': 'environment'},
                'width': {'ideal': 640}, 'height': {'ideal': 480},
                'frameRate': {'ideal': 8, 'max': 10},
            }, 'audio': False},
            video_frame_callback=detector, on_video_ended=detector.reset,
            async_processing=True, sendback_audio=False,
            video_html_attrs={'autoPlay': True, 'playsInline': True, 'muted': True},
        )
    except Exception:
        st.error('No se pudo iniciar el video. Revisá la configuración de conexión o usá una foto.')
    st.caption('Una detección por imagen, sin seguimiento temporal. El servidor limita las actualizaciones para compartir recursos. El score no es un porcentaje de certeza.')


def main():
    st.set_page_config(page_title='Detector de dados', page_icon='🎲', layout='centered')
    st.title('Detector de dados')
    st.write('Subí una foto, tomá una captura o probá la cámara en vivo.')
    st.caption('Proyecto de Aprendizaje Profundo · Lautaro Terreno')
    st.info('Un dado principal por foto. Tipos: d4, d6, d8, d10, d12 y d20. Procurá que los números se vean con claridad.')
    mode = st.radio('Entrada', ['Subir foto', 'Usar cámara', 'Cámara en vivo'], horizontal=True)
    upload = None
    if mode == 'Subir foto':
        upload = st.file_uploader('Foto del dado', type=['jpg', 'jpeg', 'png', 'webp'], help='Hasta 10 MB y 20 megapíxeles. Si tu teléfono usa HEIC, exportá la foto a JPG.')
    elif mode == 'Usar cámara':
        upload = st.camera_input('Tomar foto')
        st.caption('Si la cámara no abre, permití su uso en el navegador o elegí «Subir foto».')
    else:
        live_camera()
    if mode != 'Cámara en vivo':
        detector = st.session_state.pop('live_detector', None)
        if detector is not None:
            detector.reset()
        st.caption('La foto se envía al servidor para analizarla. Esta app no la guarda en archivos ni en una base de datos. No subas información personal.')
    if upload is not None:
        try:
            photo = read_photo(upload.getvalue())
        except (ValueError, UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            st.error(str(exc) if isinstance(exc, ValueError) else 'No pude abrir la foto. Probá con un JPG o PNG de menor tamaño.')
            return
        show_photo(photo, 'Foto a analizar')
        if st.button('Analizar dado', type='primary', width='stretch'):
            try:
                predictor, lock = load_model()
                with st.spinner('Analizando…'), lock:
                    prediction = predictor.predict_array(np.asarray(photo))
            except Exception:
                st.error('No se pudo completar la predicción. Probá nuevamente en unos instantes.')
                return
            st.subheader(f"{prediction['die_type']} · Resultado: {prediction['face_value']}")
            show_photo(annotate(photo, prediction), 'Caja propuesta por el modelo')
            st.caption(f"Score conjunto: {prediction['score']:.3f}. Combina objectness y probabilidad de clase; no es un porcentaje de certeza.")
    with st.expander('Sobre el modelo y sus límites'):
        st.write('Es el checkpoint final del informe, seleccionado en la época 117. La red se entrenó desde cero y propone una sola caja y una clase combinada de tipo y resultado.')
        st.write('En test alcanzó 43,83 % de acierto completo (clase correcta e IoU ≥ 0,50). Puede equivocarse, especialmente con d4, diseños nuevos o fotos diferentes a las de entrenamiento.')
        st.write('Siempre propone una salida, incluso si no hay un dado. Esta demo no mide IoU en tus fotos porque no tienen una caja de referencia anotada.')


if __name__ == '__main__':
    main()
