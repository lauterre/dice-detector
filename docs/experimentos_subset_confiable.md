# Experimentos con subset confiable

## Objetivo

Permitir pruebas de arquitectura y regularizacion antes de terminar la correccion manual de todas las bounding boxes. La idea es medir comportamiento del pipeline sobre datos menos ruidosos, no reportar todavia el resultado final.

## CUDA

En este entorno PyTorch detecta GPU:

```text
cuda_available=True
device_name=NVIDIA GeForce GTX 1660 SUPER
```

Las configs usan `device: auto`, por lo que el entrenamiento corre en CUDA cuando esta disponible.

## Subsets generados

### Estricto

```text
annotations/experimentos/trusted_v1/
```

Criterio:

- manual con `manual_review_status` en `corrected` u `ok`; o
- automatico con `bbox_status == auto`, confianza >= 0.85, `qa_priority == low`, sin `qa_flags` y riesgo <= 24.

### Cobertura

```text
annotations/experimentos/trusted_coverage_v1/
```

Mismo criterio estricto, pero en train agrega pocos casos low-risk si una clase queda sin ejemplos. Esto garantiza las 60 clases en train y sirve mejor para experimentar.

Regenerar despues de corregir mas bboxes:

```powershell
$env:PYTHONPATH='src'
python -m dice_detector.build_trusted_manifests `
  --output-dir annotations\experimentos\trusted_coverage_v1 `
  --min-train-per-class 5
```

Validar:

```powershell
python -m dice_detector.validate_dataset `
  --train annotations\experimentos\trusted_coverage_v1\train_manifest.jsonl `
  --valid annotations\experimentos\trusted_coverage_v1\valid_manifest.jsonl `
  --test annotations\experimentos\trusted_coverage_v1\test_manifest.jsonl `
  --expected-image-size 480
```

## Corridas preparadas

Primero probar que todo corre:

```powershell
python -m dice_detector.train_detector --config configs\experimentos\trusted_smoke_no_aug.yaml
```

Grid chico de regularizacion sin augmentacion:

```powershell
python -m dice_detector.train_detector --config configs\experimentos\trusted_wd_1e-4.yaml
python -m dice_detector.train_detector --config configs\experimentos\trusted_wd_5e-4.yaml
python -m dice_detector.train_detector --config configs\experimentos\trusted_wd_1e-3.yaml
```

Comparacion con augmentacion leve solo en train:

```powershell
python -m dice_detector.train_detector --config configs\experimentos\trusted_aug_light_wd_5e-4.yaml
```

Todas estas corridas usan:

- `train_fraction: 0.25` salvo smoke;
- validacion completa del subset confiable;
- validacion sin augmentacion;
- modelo YOLO-like desde cero.

## Monitoreo durante entrenamiento

El script imprime por epoch:

```text
train_loss, mean_iou, ap50_proxy, map50_95_proxy, class_acc, type_acc, face_acc
```

Tambien guarda:

```text
runs/experimentos/trusted_regularization/<run>/metrics_history.jsonl
runs/experimentos/trusted_regularization/<run>/summary.json
runs/experimentos/trusted_regularization/<run>/best.pt
```

Ver logs de una corrida en otra terminal:

```powershell
Get-Content runs\experimentos\trusted_regularization\wd_5e-4_s42\metrics_history.jsonl -Wait
```

Resumir todas las corridas:

```powershell
python -m dice_detector.summarize_experiments `
  --runs-root runs\experimentos\trusted_regularization `
  --output reports\experiments\trusted_regularization_summary.csv
```

La tabla queda ordenada por `best_metric`.

## Lectura recomendada

Para estos experimentos tempranos mirar:

- si `train_loss` baja de forma estable;
- si `mean_iou` sube;
- si `ap50_proxy` deja de estar cerca de cero;
- si `class_accuracy` sube solo cuando IoU tambien mejora;
- si una regularizacion mejora validacion sin romper `type_accuracy` o `face_accuracy`.

No elegir la configuracion final solo con este subset. Usarlo para descartar opciones malas y luego confirmar sobre dataset completo curado.

