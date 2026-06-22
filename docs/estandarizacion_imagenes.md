# Estandarizacion de imagenes a 480x480

## Motivacion

El dataset deberia tener imagenes homogeneas para reducir variabilidad no controlada. Se valido el tamano real de todas las imagenes referenciadas por los manifests revisados.

Resultado inicial:

- total: 28.277 imagenes;
- ya estaban en 480x480: 28.220;
- fuera de 480x480: 57.

## Correccion aplicada

Se agrego el script:

```text
src/dice_detector/standardize_images.py
```

El script:

- detecta imagenes que no son 480x480;
- guarda backup de las originales;
- redimensiona esas imagenes a 480x480;
- reescala bboxes en CSVs y JSONLs asociados;
- actualiza `width`, `height`, `output_width` y `output_height` cuando corresponde;
- escribe un resumen en `reports/image_size_standardization/summary.json`.

Comando aplicado:

```powershell
$env:PYTHONPATH='src'
python -m dice_detector.standardize_images --target-size 480
```

Backups:

```text
data/backups/non_480_images/
```

## Verificacion

Despues de la correccion:

- 28.277 / 28.277 imagenes quedaron en 480x480.
- `dice_detector.validate_dataset` paso correctamente para train/valid.

