# Reformulacion del Split del Dataset

## Estado inicial

Las imagenes estaban separadas en `dice/train` y `dice/valid`, pero provienen de frames de videos. Eso hace que train y valid compartan imagenes muy parecidas, e incluso secuencias del mismo dado/resultado.

Conteo inicial observado:

- Total JPG entre `dice/train` y `dice/valid`: 16.207.
- Por tipo de dado:
  - `d4`: 2.225
  - `d6`: 4.649
  - `d8`: 1.750
  - `d10`: 1.968
  - `d12`: 1.932
  - `d20`: 3.683

## Unificacion

Se creo una copia combinada en `data/combined/images/<tipo_dado>/`.

No se movio ni se modifico el dataset original. Cada archivo combinado tiene nombre unico y conserva la etiqueta:

```text
{die_name}_{face_value}_{split_original}_{stem_original}_{sha1_corto}.jpg
```

Ejemplo:

```text
d10_2_train_d10_2_015_af5f3aa8e7.jpg
```

Archivos generados:

- `data/combined/manifest.csv`
- `data/combined/manifest.jsonl`

Campos principales:

- `image_id`
- `original_path`
- `combined_path`
- `original_split`
- `die_name`
- `face_value`
- `source_clip_id`
- `frame_index`
- `file_sha1`
- `dhash`
- `width`
- `height`

## Similitud visual

Se calculo un hash perceptual tipo dHash por imagen. Luego se compararon imagenes dentro del mismo tipo de dado, excluyendo por defecto pares del mismo `source_clip_id`, para detectar similitudes entre clips distintos.

Corrida recomendada:

```bash
python -m dice_detector.prepare_visual_split find-similar --combined-dir data/combined --output-dir data/similarity_h2 --max-hamming 2 --max-pairs-per-image 5
```

Resultados:

- Pares similares detectados: 158.
- Grupos visuales conectados por similitud: 33.
- Grupos por clip: 51.

Archivos generados:

- `data/similarity_h2/similar_pairs.csv`
- `data/similarity_h2/visual_groups.csv`
- `data/similarity_h2/clip_groups.csv`
- `data/similarity_h2/suggested_split.csv`
- `data/similarity_h2/suggested_split_by_clip.csv`

## Split recomendado

El split recomendado por ahora es:

```text
data/similarity_h2/suggested_split_by_clip.csv
```

Motivo: separa grupos completos por `source_clip_id`, que es la unidad minima para evitar fuga entre frames del mismo video. La verificacion dio:

- Train: 12.626 imagenes.
- Valid: 3.581 imagenes.
- Fugas por `source_clip_id`: 0.

Distribucion por tipo:

| split | d4 | d6 | d8 | d10 | d12 | d20 |
|---|---:|---:|---:|---:|---:|---:|
| train | 1537 | 3610 | 1412 | 1570 | 1562 | 2935 |
| valid | 688 | 1039 | 338 | 398 | 370 | 748 |

## Nota metodologica

Los grupos visuales por dHash sirven como diagnostico de similitud, pero no conviene usarlos directamente como split final sin revision manual: por transitividad pueden conectar secuencias grandes. Para entrenamiento/evaluacion, el corte por `source_clip_id` es mas estable y defendible.
