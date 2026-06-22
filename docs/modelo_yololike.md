# Modelo YOLO-like desde cero

## Objetivo

Entrenar un unico detector para imagenes con un dado principal. El modelo predice:

- bounding box del dado;
- confianza de objeto;
- clase combinada `tipo_resultado`, por ejemplo `d20_13`.

Luego se derivan `die_type` y `face_value` separando el nombre de clase.

## Restriccion

No se cargan pesos preentrenados ni se fine-tunea YOLO. La arquitectura toma ideas de YOLO, pero se implementa en PyTorch y se inicializa desde cero.

## Arquitectura

Archivo principal: `src/dice_detector/models/yolo_like.py`.

Configuracion usada para el entrenamiento con texturas:

```text
input: RGB 320x320
clases: 60 clases combinadas tipo_resultado
base_channels: 32
num_scales: 3
parametros entrenables: 10.186.595
capas Conv2d: 33
BatchNorm2d: 30
pooling: no usa pooling
downsampling: convoluciones stride 2
upsampling: nearest-neighbor en el neck FPN
```

Componentes:

- `ConvBNAct`: convolucion, batch norm y SiLU.
- `ResidualBlock`: bloque residual chico.
- `CSPStage`: etapa con downsampling y bloques residuales, inspirada en familias Darknet/CSP.
- Neck FPN/PAN reducido: combina features profundas y superficiales para detectar dados de distintos tamanos.
- `DetectHead`: head convolucional que emite predicciones por celda.

### Detalle de bloques

`ConvBNAct`

```text
Conv2d -> BatchNorm2d -> SiLU
kernel default: 3x3
padding default: 1
stride default: 1
bias: false
```

Cuando se usa `kernel=1`, el padding es `0`.

`ResidualBlock(channels)`

```text
ConvBNAct(channels -> channels/2, kernel=1, stride=1, padding=0)
ConvBNAct(channels/2 -> channels, kernel=3, stride=1, padding=1)
skip connection: salida = entrada + bloque(entrada)
```

`CSPStage(in, out, blocks)`

```text
ConvBNAct(in -> out, kernel=3, stride=2, padding=1)
blocks x ResidualBlock(out)
```

### Backbone

Para `base_channels=32`:

```text
stem:
  ConvBNAct(3 -> 32, 3x3, stride=1, padding=1)
  ConvBNAct(32 -> 32, 3x3, stride=2, padding=1)

stage2:
  CSPStage(32 -> 64, blocks=1)    salida 80x80

stage3:
  CSPStage(64 -> 128, blocks=2)   salida 40x40

stage4:
  CSPStage(128 -> 256, blocks=2)  salida 20x20

stage5:
  CSPStage(256 -> 512, blocks=1)  salida 10x10
```

No hay max-pooling ni average-pooling. La reduccion espacial se hace siempre con convoluciones `stride=2`.

### Neck FPN/PAN

FPN top-down:

```text
lat5: ConvBNAct(512 -> 256, 1x1)
lat4: ConvBNAct(256 -> 256, 1x1)
lat3: ConvBNAct(128 -> 128, 1x1)

upsample n5 a 20x20, concat con lat4, fuse4: ConvBNAct(512 -> 256, 3x3)
upsample n4 a 40x40, concat con lat3, fuse3: ConvBNAct(384 -> 128, 3x3)
```

PAN bottom-up:

```text
down3: ConvBNAct(128 -> 256, 3x3, stride=2, padding=1)
concat con n4, pan4: ConvBNAct(512 -> 256, 3x3)

down4: ConvBNAct(256 -> 256, 3x3, stride=2, padding=1)
concat con n5, pan5: ConvBNAct(512 -> 256, 3x3)
```

### Heads de deteccion

Cada head:

```text
ConvBNAct(in_channels -> in_channels, 3x3, stride=1, padding=1)
Conv2d(in_channels -> 5 + num_classes, 1x1, stride=1, padding=0)
```

Con 60 clases, cada celda emite 65 valores.

Para entrada 320x320:

```text
head3: 40x40x65
head4: 20x20x65
head5: 10x10x65
```

Cada celda de cada escala predice:

```text
tx, ty, tw, th, objectness, class_logits...
```

Interpretacion:

- `tx, ty`: centro relativo dentro de la celda.
- `tw, th`: ancho y alto normalizados.
- `objectness`: probabilidad de que la celda contenga el dado.
- `class_logits`: clase combinada del dado.

La config permite usar `num_scales: 1`, `2` o `3`. Por defecto se usan 3 escalas.

## Funcion de perdida

Archivo principal: `src/dice_detector/losses.py`.

Como hay un dado por imagen, se usa una asignacion simple:

1. Se calcula el centro de la bbox real.
2. En cada escala, se marca como positiva la celda donde cae ese centro.
3. Esa celda aprende bbox y clase.
4. El resto aprende `objectness = 0`.

La perdida total es:

```text
loss = obj_weight * BCE(objectness)
     + bbox_weight * GIoU(pred_box, true_box)
     + class_weight * CE(class_logits, class_id)
```

Este planteo es mas simple que YOLO completo porque evita anchors, matching multi-objeto y NMS complejo. Es adecuado para el alcance actual: un dado principal por frame.

## Estrategia experimental

Primero entrenar un baseline sin augmentacion:

```powershell
python -m dice_detector.train_detector --config configs/experimentos/baseline_no_aug.yaml
```

Despues comparar estrategias con augmentacion usando submuestreo:

- gridsearch rapido: `train_fraction: 0.25`;
- validacion completa, sin augmentacion;
- confirmacion final con `train_fraction: 1.0` y varias seeds.

El trainer guarda:

- `best.pt`;
- `metrics_history.jsonl`;
- `summary.json`.

## Config con texturas DTD

Config:

```text
configs/experimentos/trusted_texture_yololike_wd_5e-4.yaml
```

Datos:

```text
train: annotations/experimentos/trusted_coverage_v1/train_manifest.jsonl
valid: annotations/experimentos/trusted_coverage_v1/valid_manifest.jsonl
image_size: 320
train_fraction: 1.0
validacion: sin augmentacion
```

Augmentacion de train:

```text
train_augment: true
train_composite_prob: 0.35
train_textures_dir: data/dtd/images
train_texture_prob: 0.90
```

Interpretacion: en 35% de los samples de train se recorta el dado, se transforma y se pega sobre un fondo nuevo. Si hay texturas DTD disponibles, 90% de esos fondos vienen de DTD; el resto usa fondos procedurales. Validacion y test no usan texturas ni augmentacion.

Hiperparametros de entrenamiento:

```text
epochs: 60
batch_size: 16
optimizer: AdamW
learning_rate: 0.001
min_learning_rate: 0.00001
scheduler: CosineAnnealingLR
weight_decay: 0.0005
patience: 12
gradient_clip_norm: 10.0
bbox_loss_weight: 5.0
objectness_loss_weight: 1.0
class_loss_weight: 1.0
device: cuda
```

Se usa `weight_decay=0.0005` porque en el grid chico fue la mejor regularizacion entre `1e-4`, `5e-4` y `1e-3`.
