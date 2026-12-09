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

## Evaluación del modelo final

El checkpoint final es `runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/best.pt`.
Se distinguen tres lecturas de las etiquetas:

- Clasificación sin IoU: compara la etiqueta emitida con la real. Es la lectura de las matrices de confusión.
- Clasificación con rechazo por IoU: una caja con IoU < 0,50 se sustituye por una etiqueta de rechazo. Cuenta como falso negativo de la clase real, sin atribuir un falso positivo a la clase rechazada. Los campos explícitos son `*_macro_f1_rejected_iou50`.
- Detección a IoU 0,50: un verdadero positivo requiere caja y etiqueta correctas. Toda caja no emparejada aporta un falso positivo y todo objeto no detectado un falso negativo. Se publica como `*_detection_macro_f1_iou50`.

El grid search, el early stopping y la selección de la época 117 emplean el score
`0.4 * map50_95_proxy + 0.4 * class_macro_f1_rejected_iou50 + 0.2 * type_macro_f1_rejected_iou50`.
Se conserva ese criterio y el checkpoint; el F1 de detección se incorpora como evaluación complementaria, no como una nueva selección basada en test.
Los antiguos `class_macro_f1`/`type_macro_f1` de los historiales de entrenamiento son aliases de las métricas con rechazo. En `evaluate_split`, las claves sin sufijo son clasificación sin IoU y `*_macro_f1_iou50` son aliases con rechazo.

Los resultados de test están en `test_evaluation/`; el resumen de validación con las tres definiciones está en `validation_evaluation/`, dentro de la carpeta del modelo final. Las curvas y el grid conservan sus valores históricos.

## Sincronización de imágenes y anotaciones

El control de dimensiones compara cada imagen física con su manifiesto. Las 57 imágenes especiales de Kaggle (32 d20 y 25 d6) se almacenan en 480 × 480. La sincronización conserva 41 cajas manuales ya expresadas en ese tamaño y reescala 16 cajas: 15 de entrenamiento y una de test. No modifica píxeles, clases ni grupos de partición.

```powershell
python -m dice_detector.synchronize_annotations
python -m dice_detector.synchronize_annotations --apply
python -m dice_detector.validate_dataset --train annotations/reviewed/train_manifest.jsonl --valid annotations/reviewed/valid_manifest.jsonl --test annotations/reviewed/test_manifest.jsonl --expected-image-size 480
```

El primer comando simula; `--apply` crea un respaldo y es idempotente. Las decisiones sobre las cajas manuales están en `configs/annotation_coordinate_spaces.json`, respaldadas por inspección visual.
El snapshot anterior de anotaciones, la evaluación anterior y el informe anterior se conservan en `reports/dataset_synchronization_20261120/originals/`.
El checkpoint no se reentrenó: sincronizar el manifiesto actual no modifica el efecto de las 15 cajas del snapshot de entrenamiento. Los resultados actuales describen ese modelo fijo, evaluado con las anotaciones de test sincronizadas.

```powershell
python -m dice_detector.evaluate_split --checkpoint runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/best.pt --manifest annotations/reviewed/test_manifest.jsonl --output-dir runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/test_evaluation --split-name test --num-workers 0
python scripts/refresh_validation_metrics.py
python -m unittest discover -s tests -v
```
