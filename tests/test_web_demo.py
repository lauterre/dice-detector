"""Checks for the packaged public demo; no photos are uploaded by these tests."""
import importlib.util
import io
import base64
import re
import sys
import unittest
import threading
from fractions import Fraction
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
import av
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'output/web_demo'
sys.path.insert(0, str(ROOT / 'src'))
from dice_detector.infer import DicePredictor

spec = importlib.util.spec_from_file_location('web_demo', PACKAGE / 'app.py')
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


class WebDemoTests(unittest.TestCase):
    def test_inline_photo_contains_image_and_bbox(self):
        original = Image.new('RGB', (400, 300), 'white')
        annotated = app.annotate(original, {'bbox': [50, 50, 200, 200]})
        markup = app.photo_html(annotated, '<script>caption</script>')
        self.assertNotIn('/media/', markup)
        self.assertNotIn('<script>', markup)
        encoded = re.search(r'data:image/png;base64,([^\"]+)', markup).group(1)
        decoded = Image.open(io.BytesIO(base64.b64decode(encoded)))
        self.assertEqual(decoded.size, original.size)
        self.assertEqual(decoded.getpixel((50, 50)), (0, 255, 117))
        self.assertEqual(original.getpixel((50, 50)), (255, 255, 255))

    def test_inline_preview_only_resizes_display_copy(self):
        original = Image.new('RGB', (2400, 1600), 'white')
        markup = app.photo_html(original, 'Foto')
        encoded = re.search(r'data:image/png;base64,([^\"]+)', markup).group(1)
        decoded = Image.open(io.BytesIO(base64.b64decode(encoded)))
        self.assertLessEqual(max(decoded.size), 1280)
        self.assertEqual(original.size, (2400, 1600))

    def test_photo_flow_renders_both_inline_images(self):
        from streamlit.testing.v1 import AppTest
        photo = io.BytesIO()
        Image.new('RGB', (400, 300), 'white').save(photo, format='PNG')
        with patch('streamlit.file_uploader', return_value=photo):
            at = AppTest.from_file(str(PACKAGE / 'app.py')).run(timeout=60)
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(sum('data:image/png;base64,' in x.value for x in at.markdown), 1)
            at.button[0].click().run(timeout=60)
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(sum('data:image/png;base64,' in x.value for x in at.markdown), 2)
            self.assertEqual(len(at.subheader), 1)

    def test_live_callback(self):
        class Predictor:
            calls = 0
            def predict_array(self, image):
                self.calls += 1
                return {'bbox': [10, 40, 80, 90], 'die_type': 'd6', 'face_value': 3, 'score': 0.5}
        predictor = Predictor()
        detector = app.LiveDetector(predictor, threading.Lock(), interval=100)
        frame = av.VideoFrame.from_ndarray(np.zeros((480, 640, 3), dtype=np.uint8), format='rgb24')
        frame.pts, frame.time_base = 100, Fraction(1, 90000)
        first = detector(frame)
        self.assertEqual(first.pts, 100)
        self.assertEqual(first.time_base, frame.time_base)
        self.assertEqual(predictor.calls, 1)
        changed = av.VideoFrame.from_ndarray(np.full((480, 640, 3), 255, dtype=np.uint8), format='rgb24')
        second = detector(changed)
        self.assertEqual(predictor.calls, 1)
        np.testing.assert_array_equal(first.to_ndarray(format='rgb24'), second.to_ndarray(format='rgb24'))
        detector.reset()
        detector(changed)
        self.assertEqual(predictor.calls, 2)

    def test_live_busy_and_failure_release_lock(self):
        class Predictor:
            def predict_array(self, image):
                raise RuntimeError('simulated failure')
        lock = threading.Lock()
        detector = app.LiveDetector(Predictor(), lock)
        frame = av.VideoFrame.from_ndarray(np.zeros((1080, 1920, 3), dtype=np.uint8), format='rgb24')
        with lock:
            result = detector(frame)
        self.assertEqual((result.width, result.height), (640, 360))
        detector(frame)
        self.assertFalse(lock.locked())
        self.assertIsNone(detector.last_output)

    def test_live_ui_configuration(self):
        from streamlit.testing.v1 import AppTest
        with patch('streamlit_webrtc.webrtc_streamer') as mocked:
            at = AppTest.from_file(str(PACKAGE / 'app.py')).run(timeout=60)
            at.radio[0].set_value('Cámara en vivo').run(timeout=60)
            self.assertEqual(len(at.exception), 0)
            mocked.assert_called_once()
            kwargs = mocked.call_args.kwargs
            self.assertFalse(kwargs['media_stream_constraints']['audio'])
            self.assertTrue(callable(kwargs['video_frame_callback']))
            at.radio[0].set_value('Subir foto').run()
            self.assertEqual(len(at.exception), 0)

    def test_invalid_photo(self):
        with self.assertRaises(Exception):
            app.read_photo(b'not an image')

    def test_size_limit(self):
        with self.assertRaises(ValueError):
            app.read_photo(b'x' * (app.MAX_BYTES + 1))

    def test_exif_orientation(self):
        photo = Image.new('RGB', (80, 40), 'red')
        exif = Image.Exif()
        exif[274] = 6
        buf = io.BytesIO()
        photo.save(buf, format='JPEG', exif=exif)
        self.assertEqual(app.read_photo(buf.getvalue()).size, (40, 80))

    def test_checkpoint_and_predictions_identical(self):
        torch.set_num_threads(2)
        original = DicePredictor(ROOT / 'runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/best.pt', device='cpu')
        exported = DicePredictor(PACKAGE / 'checkpoint.pt', device='cpu')
        self.assertEqual(original.class_names, exported.class_names)
        for key, value in original.model.state_dict().items():
            self.assertTrue(torch.equal(value, exported.model.state_dict()[key]), key)
        rng = np.random.default_rng(42)
        for shape in [(480, 480, 3), (700, 400, 3), (320, 640, 3)]:
            photo = rng.integers(0, 256, shape, dtype=np.uint8)
            self.assertEqual(original.predict_array(photo), exported.predict_array(photo))

    def test_streamlit_starts(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(PACKAGE / 'app.py')).run(timeout=60)
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.title[0].value, 'Detector de dados')
        at.radio[0].set_value('Usar cámara').run()
        self.assertEqual(len(at.exception), 0)


if __name__ == '__main__':
    unittest.main()
