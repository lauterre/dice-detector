# Revision manual de bounding boxes

Hay dos herramientas disponibles:

1. `review_bboxes_cv.py`: editor con ventana OpenCV, mouse y teclado. No requiere Streamlit.
2. `app_review_bboxes.py`: app Streamlit con filtros y edicion numerica. Requiere tener `streamlit` instalado.

## Editor OpenCV recomendado

Revisar la lista global priorizada por QA:

```powershell
$env:PYTHONPATH='src'
python -m dice_detector.review_bboxes_cv --ids-file reports/global_bbox_qa/review_ids_top800.txt --pending-only
```

Revisar el CSV global priorizado, equivalente al comando anterior pero usando el archivo completo:

```powershell
$env:PYTHONPATH='src'
python -m dice_detector.review_bboxes_cv --ids-file reports/global_bbox_qa/bbox_review_candidates_top800.csv --pending-only
```

Revisar primero las cajas de baja confianza:

```powershell
$env:PYTHONPATH='src'
python -m dice_detector.review_bboxes_cv --source dados480 --status low_confidence --pending-only
```

Revisar tambien las dudosas por heuristica (`touches_edge`, `auto_grabcut`, baja confianza, etc.):

```powershell
$env:PYTHONPATH='src'
python -m dice_detector.review_bboxes_cv --source dados480 --only-doubtful --pending-only
```

Revisar todas:

```powershell
$env:PYTHONPATH='src'
python -m dice_detector.review_bboxes_cv --source all --status all
```

Filtrar una clase puntual:

```powershell
$env:PYTHONPATH='src'
python -m dice_detector.review_bboxes_cv --source dados480 --label d20_13 --status all
```

## Controles

- Arrastrar con click izquierdo: dibujar una nueva bbox.
- `o`: marcar la bbox actual como OK.
- `s`: guardar la bbox actual como corregida.
- `b`: marcar como bbox mala.
- `u`: marcar como dudosa.
- `r`: resetear visualmente a la bbox automatica.
- `d`: borrar el override manual de la imagen actual.
- `n` o espacio: siguiente imagen.
- `p`: imagen anterior.
- `q` o `Esc`: salir.

La caja roja fina es la bbox automatica original. La caja verde es la bbox efectiva que se va a guardar.

## Archivos de salida

El editor no modifica `data/bboxes/bboxes.csv`.

Guarda las correcciones en:

```text
data/bboxes/manual_bbox_overrides.csv
```

Al salir con `q` o `Esc`, genera una version aplicando las correcciones:

```text
data/bboxes/bboxes_reviewed.csv
```

Por rendimiento, el editor OpenCV no reescribe `bboxes_reviewed.csv` despues de cada tecla. Si necesitas ese comportamiento mas conservador, usar `--save-reviewed-each-action`, aunque puede ser lento en carpetas sincronizadas como OneDrive.

Para entrenamiento, conviene usar `bboxes_reviewed.csv` cuando ya haya revisiones manuales.

## Despues de nuevas correcciones

Cuando termines otra tanda de revision manual, regenerar batches visuales y manifests de entrenamiento:

```powershell
$env:PYTHONPATH='src'
python -m dice_detector.build_visual_batches --bboxes data\bboxes\bboxes_reviewed.csv --output-dir data\visual_batches_reviewed --max-hamming 8 --relaxed-hamming 14 --max-color-distance 0.32 --max-pairs-per-image 12
python -m dice_detector.build_training_manifests --input data\visual_batches_reviewed\manifest_with_visual_batches.csv --output-dir annotations\reviewed --valid-fraction 0.15 --test-fraction 0.15 --seed 42
```

Validar que no haya fuga de grupos:

```powershell
$env:PYTHONPATH='src'
python -m dice_detector.validate_dataset --train annotations\reviewed\train_manifest.jsonl --valid annotations\reviewed\valid_manifest.jsonl
```

## QA global de bounding boxes

Para recalcular el ranking global de riesgo:

```powershell
$env:PYTHONPATH='src'
python -m dice_detector.score_bbox_quality --bboxes data\bboxes\bboxes_reviewed.csv --output-dir reports\global_bbox_qa --candidate-threshold 30 --candidate-limit 800 --grid-images 80 --progress-every 2000
```

Archivos principales:

- `reports/global_bbox_qa/bbox_quality_all.csv`: score de todas las imagenes.
- `reports/global_bbox_qa/bbox_review_candidates.csv`: todas las candidatas sobre el umbral.
- `reports/global_bbox_qa/bbox_review_candidates_top800.csv`: primeras 800 candidatas.
- `reports/global_bbox_qa/review_ids_top800.txt`: lista directa para `--ids-file`.
- `reports/global_bbox_qa/bbox_review_candidates_top80_grid.jpg`: grilla visual de las primeras 80.

## App Streamlit opcional

Si Streamlit esta instalado:

```powershell
$env:PYTHONPATH='src'
python -m streamlit run src/dice_detector/app_review_bboxes.py --server.port 8502
```

Luego abrir:

```text
http://localhost:8502
```
