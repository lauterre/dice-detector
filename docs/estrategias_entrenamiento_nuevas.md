# Estrategias nuevas de entrenamiento

## 1. Augmentacion con fondos controlados

Objetivo: comparar el YOLO-like propio contra variantes de compositing mas simples y controlables que DTD/texturas reales.

Nuevos modos en `train_background_mode`:

- `solid`: fondo liso con ruido minimo.
- `simple`: mezcla aleatoria de `solid`, `gradient` y `paper`.
- `mixed`: mezcla historica de ruido, madera, papel, rayas y gradiente.
- `texture`: fuerza texturas cuando `train_textures_dir` esta disponible.

Configs listas:

```powershell
python -m dice_detector.train_detector --config configs\experimentos\trusted_composite_solid_wd_5e-4.yaml
python -m dice_detector.train_detector --config configs\experimentos\trusted_composite_simple_wd_5e-4.yaml
python -m dice_detector.train_detector --config configs\experimentos\trusted_texture_yololike_wd_5e-4.yaml
```

Para una corrida mas grande sobre `annotations/reviewed`:

```powershell
python -m dice_detector.train_detector --config configs\experimentos\reviewed_composite_simple_wd_5e-4.yaml
```

Auditar visualmente samples:

```powershell
python -m dice_detector.augmentation samples --manifest annotations\reviewed\train_manifest.jsonl --output-dir reports\augmentation_samples\simple --count 24 --background-mode simple --texture-prob 0.0
python -m dice_detector.augmentation samples --manifest annotations\reviewed\train_manifest.jsonl --output-dir reports\augmentation_samples\solid --count 24 --background-mode solid --texture-prob 0.0
```

## 2. Two-stage desde cero

Objetivo: separar el problema en:

1. detector de bbox + clasificador de tipo de dado (`d4`, `d6`, `d8`, `d10`, `d12`, `d20`);
2. clasificadores de resultado especificos por tipo, entrenados sobre crops.

Config lista:

```powershell
python -m dice_detector.train_two_stage --config configs\experimentos\two_stage_simple.yaml
```

Salidas:

- `box_type_best.pt`: detector bbox + tipo.
- `d4_face_best.pt`, `d6_face_best.pt`, etc.: clasificadores de resultado por tipo.
- `*_history.jsonl` y `summary.json`.

## 3. Fine-tuning YOLO preentrenado

Se deja `yolo26n.pt` como default porque la documentacion actual de Ultralytics presenta YOLO26 como familia vigente, con modelos detect preentrenados en COCO y descarga automatica en primer uso.

Preparar dataset en formato Ultralytics:

```powershell
python -m dice_detector.prepare_ultralytics_dataset --train annotations\reviewed\train_manifest.jsonl --valid annotations\reviewed\valid_manifest.jsonl --test annotations\reviewed\test_manifest.jsonl --class-names annotations\reviewed\class_names.json --output-dir data\ultralytics\dice_class60 --class-mode class60
```

Entrenar fine-tuning:

```powershell
python -m dice_detector.train_ultralytics_yolo --config configs\experimentos\yolo26n_finetune_class60.yaml
```

Nota: `class60` entrena deteccion directa de `dado_tipo_resultado`, comparable con el YOLO-like original. Si se quiere solo detector de dado, exportar con `--class-mode die` y crear una config apuntando al nuevo `data.yaml`.
