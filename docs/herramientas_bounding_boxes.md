# Herramientas simples para generar bounding boxes

## Opcion elegida: OpenCV

Para este dataset conviene empezar con procesamiento clasico de imagen porque las fotos suelen tener un dado principal relativamente centrado. La implementacion actual usa OpenCV y combina:

- conversion a gris y HSV;
- thresholding global con Otsu;
- thresholding adaptativo para cambios de iluminacion;
- mascara por saturacion para dados con color;
- apertura/cierre morfologico para limpiar ruido y cerrar huecos;
- contornos y bounding rectangles para extraer regiones candidatas;
- GrabCut como fallback cuando la region candidata es demasiado grande o toca demasiados bordes.

Comando usado:

```bash
python -m dice_detector.generate_bboxes --input data/combined/manifest.csv --output-dir data/bboxes --progress-every 1000
```

Salidas:

- `data/bboxes/bboxes.csv`
- `data/bboxes/bboxes.jsonl`
- `data/bboxes/summary.json`

Resultado de la corrida actual:

- Total: 16.207 imagenes.
- `auto`: 16.206.
- `low_confidence`: 1.

## Columnas de bbox

El CSV conserva la trazabilidad del dataset combinado y agrega:

- `bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2`: coordenadas absolutas en pixeles.
- `bbox_cx_norm`, `bbox_cy_norm`, `bbox_w_norm`, `bbox_h_norm`: formato YOLO normalizado.
- `bbox_confidence`: confianza heuristica.
- `bbox_status`: `auto`, `auto_grabcut`, `low_confidence` o `read_error`.
- `bbox_method`: version del metodo usado.

## Herramientas consideradas

- OpenCV thresholding: simple threshold, adaptive threshold y Otsu.
- OpenCV morphological operations: apertura/cierre para limpiar mascaras.
- OpenCV contours: `findContours` y bounding boxes sobre componentes.
- OpenCV GrabCut: refinamiento de foreground/background a partir de una caja inicial.
- scikit-image: alternativa con `threshold_otsu`, labeling y `regionprops`.

## Riesgo principal

Estas cajas son pseudo-labels, no ground truth manual. Para entrenar deteccion, conviene revisar visualmente una muestra estratificada y corregir manualmente los casos malos antes de tomar el CSV como etiqueta definitiva.

Notebook de auditoria:

```text
notebooks/visualizar_bounding_boxes.ipynb
```
