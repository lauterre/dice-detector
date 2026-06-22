# Dice Detector

Proyecto end-to-end de aprendizaje profundo para detectar un dado principal por imagen/frame, dibujar su bounding box y clasificar tipo + resultado. El modelo es un detector YOLO-like implementado en PyTorch y entrenado desde cero, sin pesos preentrenados ni fine-tuning.

## Estructura

- `docs/propuesta_trabajo.md`: propuesta inicial.
- `src/dice_detector/annotations.py`: genera bounding boxes automaticas con OpenCV.
- `src/dice_detector/dataset.py`: dataset de deteccion con letterbox deterministico y augmentacion bbox-safe train-only.
- `src/dice_detector/models/yolo_like.py`: detector YOLO-like propio.
- `src/dice_detector/train_detector.py`: entrenamiento del detector desde cero.
- `src/dice_detector/evaluate.py`: evaluacion del detector.
- `src/dice_detector/app.py`: app local Streamlit.
- `configs/detector_yololike.yaml`: configuracion reproducible.

## Instalacion

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Notas Metodologicas

- El modelo final no carga pesos de YOLO ni de otros detectores.
- Se entrena un unico modelo: el detector YOLO-like propio.
- Las clases son combinadas, por ejemplo `d6_4` o `d20_13`; desde ellas se derivan `die_type` y `face_value`.
- Validacion y test no usan augmentacion sintetica.
- Validacion y test usan solo resize/pad deterministico y normalizacion a tensor.
- La metrica `map50_95_proxy` implementada es una aproximacion para el caso de una prediccion y un objeto por imagen; para el reporte final se puede reemplazar por TorchMetrics mAP si se desea una metrica COCO completa.
