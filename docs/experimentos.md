# Organizacion minima de experimentos

## Objetivo

Comparar de forma reproducible un baseline sin augmentacion contra estrategias futuras de augmentacion, sin cambiar el modelo ni los notebooks. La unidad de comparacion es un run entrenado con una config, una seed y un manifest de train definido.

## Archivos de configuracion

- `configs/experimentos/baseline_no_aug.yaml`: baseline ejecutable con `train_augment: false` y `train_composite_prob: 0.0`.
- `configs/experimentos/gridsearch_augmentacion.yaml`: plan declarativo para gridsearch, submuestreo, naming, seeds y metricas.
- `configs/detector_yololike.yaml`: config actual del proyecto; se mantiene como referencia reproducible existente.

El baseline se puede entrenar con:

```powershell
python -m dice_detector.train_detector --config configs/experimentos/baseline_no_aug.yaml
```

## Naming de runs

Usar un `run_id` estable:

```text
{date}_{stage}_{strategy}_s{seed}_f{train_fraction}_lr{learning_rate}_cp{train_composite_prob}
```

Ejemplos:

```text
20260617_grid_baseline_no_aug_s42_f025_lr0.001_cp0.00
20260617_full_aug_geom_photo_composite25_s1337_f100_lr0.001_cp0.25
```

Guardar cada salida bajo:

```text
runs/experimentos/{run_id}/
```

Para la config baseline ya ejecutable se usa una ruta simple:

```text
runs/experimentos/baseline_no_aug/s42/
```

## Seeds

Usar dos niveles:

- Gridsearch rapido: `42`.
- Confirmacion: `42`, `1337`, `2026`.

El gridsearch con una sola seed sirve para filtrar candidatos. La conclusion final debe salir de confirmation con las tres seeds, reportando media y desvio.

## Gridsearch con submuestreo simple

La primera etapa debe entrenar pocos epochs sobre una submuestra estratificada por `class_name` del train:

- `train_fraction: 0.25`.
- `valid_fraction: 1.0`.
- `min_examples_per_class: 1`.
- misma submuestra para todas las estrategias de una misma seed.
- validacion completa, sin augmentacion; solo resize/pad deterministico y normalizacion.

Manifests sugeridos:

```text
annotations/experimentos/subsets/seed_{seed}/train_f{train_fraction}.jsonl
```

Estrategias iniciales:

- `baseline_no_aug`: train sin augmentacion ni compositing.
- `aug_geom_photo`: train con augmentacion geometrica/fotometrica bbox-safe.
- `aug_geom_photo_composite25`: train con augmentacion mas 25% compositing.
- `aug_geom_photo_composite40`: train con augmentacion mas 40% compositing.

Promover como maximo dos estrategias a entrenamiento completo, siempre incluyendo el baseline.

## Metricas a registrar

Registrar por epoch cuando el entrenamiento las imprima y conservar las mejores del checkpoint:

- `train_loss`.
- `mean_iou`.
- `ap50_proxy`.
- `map50_95_proxy`.
- `class_accuracy`.
- `type_accuracy`.
- `face_accuracy`.
- `best_epoch`.
- `early_stop_epoch`.
- `wall_time_minutes`.

Score primario:

```text
0.5 * map50_95_proxy + 0.5 * class_accuracy
```

Desempates:

1. `type_accuracy`.
2. `face_accuracy`.
3. `mean_iou`.

## Comparacion de resultados

Armar una tabla por run con:

```text
run_id,strategy,seed,train_fraction,mean_iou,ap50_proxy,map50_95_proxy,class_accuracy,type_accuracy,face_accuracy,primary_score,best_epoch
```

Para gridsearch, ordenar por `primary_score` y revisar que ninguna estrategia gane solo por una diferencia marginal menor a 2 puntos porcentuales.

Para confirmation, comparar por estrategia agregando las tres seeds:

```text
strategy,primary_score_mean,primary_score_std,map50_95_mean,class_accuracy_mean,type_accuracy_mean,face_accuracy_mean
```

Una estrategia futura reemplaza al baseline solo si:

- mejora el `primary_score_mean`;
- no reduce claramente `type_accuracy_mean` o `face_accuracy_mean`;
- mantiene estabilidad razonable entre seeds;
- la mejora aparece tambien en validacion completa sin augmentacion.

## Regla practica de reporte

Reportar siempre el baseline junto al mejor candidato, aun si el candidato no lo supera. Eso permite defender si la augmentacion ayuda, no cambia el resultado o degrada el desempeno por ruido sintetico.
