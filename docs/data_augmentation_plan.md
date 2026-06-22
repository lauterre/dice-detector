# Plan de procesamiento y augmentacion de datos

## Objetivo

El dataset tiene dos sesgos fuertes:

- muchas imagenes del dataset original vienen de frames de videos, con fondos y posiciones muy parecidas;
- parte de la data nueva tiene fondos mas variados, pero las bboxes automaticas no siempre son perfectas.

La augmentacion busca que el detector no memorice centro, fondo ni escala, y que aprenda a localizar el dado en condiciones mas variadas.

## Fuente de fondos/texturas

### DTD Oxford

El Describable Textures Dataset (DTD) de Oxford/VGG es una coleccion de texturas en condiciones naturales, publicada para investigacion. Tiene 5,640 imagenes, 47 categorias y 120 imagenes por categoria. Las imagenes estan organizadas por categorias de textura y tienen tamanos aproximados entre 300x300 y 640x640.

Uso recomendado en este proyecto:

- descargarlo localmente en `data/dtd/`;
- usar `data/dtd/images/<categoria>/*.jpg` como banco de fondos;
- usar DTD/compositing fuerte solo para train; validacion y test no generan ejemplos sinteticos.

Nota legal: la pagina oficial indica uso para investigacion y las imagenes provienen de Google/Flickr. Para el trabajo academico es razonable como fuente experimental; no lo trataria como material comercial sin revisar derechos.

Fuente: https://www.robots.ox.ac.uk/~vgg/data/dtd/

### Alternativas

- Fondos propios: fotos vacias de mesas, papeles, madera, tapetes, carpetas, cuadernos. Es la opcion mas limpia y cercana al dominio.
- Poly Haven Textures: texturas CC0, utiles si se quiere evitar friccion legal. Usar mapas `diffuse/albedo/color`.
- Fondos procedurales: ruido, gradientes, madera sintetica, franjas, papel. Ya hay implementacion local como fallback cuando DTD no esta descargado.

## Implementacion local

Modulo:

```text
src/dice_detector/augmentation.py
```

Generar muestras:

```powershell
$env:PYTHONPATH='src'
python -m dice_detector.augmentation samples --manifest annotations\reviewed\train_manifest.jsonl --textures-dir data\dtd\images --output-dir reports\augmentation_samples --count 16 --output-size 480
```

Si `data/dtd/images` existe, se usan texturas DTD. Si no existe, se usan fondos procedurales.

Este comando esta pensado para auditar visualmente la augmentacion de train. Si se le pasa un manifest de validacion/test, el CLI falla por defecto para evitar contaminar evaluaciones con DTD/compositing.

Salida principal:

```text
reports/augmentation_samples/augmentation_samples_grid.jpg
```

## Pipeline propuesto

1. Leer imagen real y bbox revisada.
2. Recortar el dado con la bbox.
3. Estimar una mascara aproximada del crop.
4. Aplicar transformaciones al dado:
   - escala;
   - rotacion;
   - perspectiva leve;
   - cambios de color/luz.
5. Elegir fondo:
   - DTD si esta disponible;
   - fondo procedural como fallback;
   - fondos propios en una etapa posterior.
6. Pegar el dado en una posicion aleatoria.
7. Agregar sombra/contact blur.
8. Recalcular bbox desde la mascara transformada.
9. Aplicar ruido global leve: blur, brillo/contraste, ruido gaussiano, compresion JPEG.

## Recomendaciones para entrenamiento/evaluacion

- Usar augmentacion geometrica/fotometrica y compositing fuerte solo en train para robustecer el modelo.
- Mantener validacion y test reales, sin augmentacion aleatoria ni DTD/compositing, como referencia de generalizacion.
- Procesar validacion/test solo con resize + pad tipo letterbox y normalizacion deterministica a tensor.
- Empezar con 20-40% de muestras sinteticas por epoch, no 100%.
- Evitar flips horizontales/verticales por defecto, porque pueden alterar la lectura de numeros como 6/9.
- Medir ablation:
  - sin compositing;
  - train con augmentacion geometrica/fotometrica;
  - train con compositing procedural;
  - train con DTD/fondos reales.

## Limitacion actual

Como solo tenemos bounding boxes y no mascaras perfectas, el recorte puede arrastrar algo del fondo original. Esto es aceptable para una primera estrategia de robustez, pero si se quiere compositing mas realista se deberian generar mascaras mejores para un subconjunto del dataset.

## Referencias

- DTD Oxford/VGG: https://www.robots.ox.ac.uk/~vgg/data/dtd/
- Albumentations paper: https://arxiv.org/abs/1809.06839
- Albumentations bounding boxes: https://albumentations.ai/docs/examples/example-bboxes/
