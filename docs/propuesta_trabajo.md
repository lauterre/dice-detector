# Detector de Dados con Aprendizaje Profundo

## Objetivo

El trabajo final propone disenar, entrenar y evaluar un sistema end-to-end para detectar un dado principal en una imagen o frame de video, dibujar su bounding box y clasificar tanto el tipo de dado como el valor visible. El alcance evaluable queda restringido a un dado principal por imagen, porque el dataset disponible esta organizado alrededor de ese caso.

La restriccion metodologica central es que el modelo se entrena desde cero. No se usaran pesos preentrenados ni fine-tuning de YOLO, Faster R-CNN u otros detectores. Si se tomaran ideas arquitectonicas conocidas, en particular detectores single-stage tipo YOLO, para implementar una arquitectura propia en PyTorch.

## Problema, Hipotesis y Metricas

El problema se formula como deteccion de objetos con clasificacion multiclase. Cada imagen tendra una caja `bbox = (x1, y1, x2, y2)` y una clase combinada `{tipo}_{valor}`, por ejemplo `d6_4` o `d20_13`. Desde esa clase combinada se derivan las salidas pedidas: tipo de dado y numero visible.

Hipotesis principal: un detector convolucional liviano, entrenado desde cero con anotaciones semi-automaticas curadas y augmentacion fuerte, puede aprender simultaneamente la localizacion del dado y la clasificacion de tipo/resultado con desempeno suficiente para una demo en video local.

Las metricas objetivo seran `mAP@50`, `mAP@50:95`, precision, recall, accuracy de tipo, accuracy de resultado y matriz de confusion por clase combinada. Para el deploy se reportara latencia o FPS aproximado en video local.

## Dataset y Anotaciones

El dataset local se encuentra en `dice/` y contiene splits `train` y `valid` por tipo de dado (`d4`, `d6`, `d8`, `d10`, `d12`, `d20`). Las etiquetas de tipo y valor se derivan de nombres de archivo y manifests existentes. Las imagenes provienen de videos/capturas por grupos, por lo que el split debe evitar fuga entre frames muy similares.

Como faltan bounding boxes manuales, se generaran con procesamiento clasico:

- segmentacion por intensidad/color con Otsu, adaptive threshold y HSV;
- limpieza con operaciones morfologicas;
- extraccion de contornos/componentes conectadas;
- seleccion de la region mas grande y centrada;
- fallback con GrabCut cuando la mascara sea debil.

Luego se revisara una muestra estratificada de 100 a 200 imagenes. Las cajas se marcaran como `auto`, `corrected` o `low_confidence`, y se compararan contra cajas manuales en esa muestra usando IoU.

## Modelo y Entrenamiento

Se implementara un unico modelo entrenado desde cero: un detector YOLO-like propio en PyTorch.

La arquitectura tendra:

- backbone convolucional pequeno tipo Darknet/CSP simplificado;
- neck tipo FPN/PAN reducido para combinar escalas;
- head single-stage con prediccion de bbox, objectness y clase;
- loss compuesta por GIoU/CIoU para bbox, BCE para objectness y cross entropy/BCE para clase.

El entrenamiento usara inicializacion aleatoria, seeds fijas, weight decay, warmup, scheduler, early stopping y busqueda de hiperparametros acotada. No se entrenara un segundo modelo baseline, para concentrar el esfuerzo en un unico detector completo y defendible.

## Tratamiento de Imagenes

La entrada principal sera RGB. Se evaluara escala de grises como ablation solo si queda tiempo, no como pipeline principal. Para entrenamiento se usaran augmentaciones compatibles con bounding boxes: traslacion, escala, rotacion leve, perspectiva leve, cambios de brillo/contraste/color, blur, motion blur, ruido y compresion JPEG.

Tambien se generaran ejemplos sinteticos solo para entrenamiento mediante copy-paste/compositing del dado recortado sobre fondos texturados o procedurales. Validacion y test conservaran transformaciones deterministicas para medir generalizacion real.

## Deploy y Entregables

El deploy sera una app local con Streamlit que procese imagen, video o webcam, y muestre bounding box, tipo, resultado y confianza. La app usara el checkpoint entrenado del detector YOLO-like desde cero.

Entregables previstos:

- repositorio reproducible con `requirements.txt`, seeds, configs y comandos;
- script de generacion/curacion de annotations;
- detector YOLO-like entrenado desde cero;
- evaluacion cuantitativa y analisis de errores;
- reporte final y presentacion;
- demo local de inferencia en vivo.

## Riesgos

El principal riesgo es entrenar un detector desde cero con un dataset relativamente chico y correlacionado por frames de video. Se mitigara con splits por clip, augmentacion fuerte, revision de annotations y una arquitectura liviana.
