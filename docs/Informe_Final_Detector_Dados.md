# Anexo III - Informe Final

# Detección y clasificación de dados poliédricos mediante un modelo YOLO-like entrenado desde cero

Estudiante: [Completar nombre y apellido]

Director/a: [Completar]

Materia: Aprendizaje Profundo

Período: [Completar]

Licenciatura en Ciencia de Datos

[[PAGEBREAK]]

# Presentación del proyecto

Los dados poliédricos utilizados en juegos de rol presentan un problema visual más complejo que el dado cúbico tradicional. Además del dado de seis caras (d6), existen dados de cuatro, ocho, diez, doce y veinte caras (d4, d8, d10, d12 y d20). Cada tipo tiene una geometría distinta y cada imagen contiene, además, un resultado visible que debe ser interpretado. La apariencia cambia con el color y la transparencia del material, la tipografía, la orientación, la iluminación, la distancia a la cámara y el fondo. En los dados de muchas caras, el número ocupa una región pequeña y puede aparecer inclinado, parcialmente sombreado o rodeado por otros números.

El objetivo de este proyecto fue diseñar, entrenar y evaluar un sistema de aprendizaje profundo capaz de recibir una imagen o un cuadro de video, localizar un dado principal mediante una bounding box y clasificar simultáneamente su tipo y el valor de la cara visible. El alcance experimental se restringió a una única instancia principal por imagen. Esta decisión no es solamente una simplificación técnica: los datos disponibles estaban organizados alrededor de ese caso y permitían formular una asignación clara entre una imagen, una caja y una etiqueta.

El problema se representó mediante 60 clases combinadas. Una etiqueta como d6_4 significa “dado de seis caras cuyo resultado visible es cuatro”, mientras que d20_13 representa un dado de veinte caras con resultado trece. A partir de esa clase combinada se derivan dos salidas semánticas: el tipo de dado y el valor de la cara. Esta formulación permitió resolver localización y clasificación con una única red y una única pasada de inferencia.

La hipótesis de trabajo fue que un detector convolucional liviano, entrenado desde cero y acompañado por un proceso cuidadoso de construcción del dataset, podía aprender la tarea sin utilizar pesos preentrenados. La arquitectura toma ideas de la familia YOLO, que formula la detección como una predicción unificada de cajas y probabilidades a partir de la imagen completa [1], pero fue implementada específicamente para este proyecto en PyTorch. Por lo tanto, no se realizó fine-tuning de un modelo YOLO externo ni se cargaron pesos aprendidos sobre COCO, ImageNet u otro conjunto.

El desafío central no estuvo limitado a la red neuronal. Para entrenar un detector se necesitan cajas razonablemente precisas, diversidad visual y una separación entre entrenamiento y evaluación que no permita memorizar secuencias casi idénticas. En este proyecto fue necesario construir el pipeline completo: recopilar y homogeneizar imágenes, derivar etiquetas, proponer bounding boxes con visión por computadora tradicional, auditar y corregir errores, agrupar imágenes similares, generar particiones sin fuga, diseñar augmentaciones seguras para cajas, implementar el modelo, buscar hiperparámetros y analizar sus errores.

Las tareas realizadas fueron:

- Integrar un conjunto inicial descargado de Kaggle con una nueva colección de fotografías propias.

- Estandarizar tamaños, nombres, etiquetas y trazabilidad de todas las imágenes.

- Generar pseudoetiquetas de localización mediante OpenCV.

- Diseñar un sistema de flags y puntajes de riesgo para revisar primero las cajas con mayor probabilidad de error.

- Construir un editor para aceptar o corregir manualmente bounding boxes.

- Evitar fuga entre cuadros de un mismo video y entre fotografías visualmente similares.

- Entrenar desde cero un detector YOLO-like multiescala.

- Evaluar localización, clase combinada, tipo de dado y cara visible.

- Preparar inferencia sobre imágenes y video y una aplicación local en Streamlit.

[[PLACEHOLDER:Figura 1. Incluir una composición con ejemplos de las dos fuentes de datos: cuadros del dataset descargado de Kaggle y fotografías propias tomadas con la Canon PowerShot SX40 HS. Conviene mostrar distintos tipos de dado, fondos, escalas e iluminaciones.|Comparación visual de las fuentes de datos.]]

# Descripción de las actividades realizadas

## Recolección e integración de las imágenes

El punto de partida fue un dataset descargado de Kaggle con 16.207 imágenes. Este conjunto contenía ejemplos de d4, d6, d8, d10, d12 y d20, organizados inicialmente en carpetas de entrenamiento y validación. Las imágenes provenían de cuadros extraídos de videos, por lo que muchas eran consecutivas y casi idénticas. En el conteo inicial había 2.225 imágenes de d4, 4.649 de d6, 1.750 de d8, 1.968 de d10, 1.932 de d12 y 3.683 de d20.

Esta primera fuente fue útil por su volumen, pero introducía un sesgo importante: un modelo podía aprender el fondo, el recorrido del dado o pequeñas variaciones entre cuadros, en lugar de aprender rasgos generales. El dataset no incluía un identificador que indicara de qué video provenía cada imagen. Para reconstruir esa información agrupé archivos mediante similitud visual y validé manualmente los grupos, infiriendo cuáles probablemente pertenecían a una misma secuencia. Esa agrupación quedó reflejada en los nombres y en los manifiestos junto con la numeración de los cuadros, el tipo de dado, el hash del archivo y un hash perceptual.

La fuente de Kaggle solamente informaba el tipo de dado. Para convertir el problema en una clasificación de tipo y resultado revisé las imágenes y anoté manualmente el valor de la cara visible. Esa etiqueta se incorporó al nombre de los archivos y posteriormente a los manifiestos como face_value y class_name. Este paso fue el que permitió construir las 60 clases combinadas tipo_resultado.

Para ampliar el dominio tomé una segunda colección de 12.070 fotografías con una cámara Canon PowerShot SX40 HS. Las fotografías incluyeron cambios de fondo, posición, escala, color, tipo y resultado. Los originales registrados en el manifiesto tenían resoluciones de 2112 × 2112, 2816 × 2112 o 2112 × 2816 píxeles. De las 12.070 imágenes, 11.644 ya figuraban como cuadradas y 426 provenían de capturas no cuadradas. Todas terminaron en archivos de 480 × 480 píxeles. Esta tanda se identificó como dados480 para no confundirla con los cuadros del dataset original.

El preprocesamiento previo de esta segunda fuente produjo una imagen cuadrada por fotografía y luego la redimensionó a 480 × 480. El manifiesto conserva ancho y alto de origen, ancho y alto de salida y un indicador de si la entrada era no cuadrada. El script exacto con el que se realizó el primer recorte de estas fotografías no quedó versionado en el repositorio; por esa razón, este informe documenta el resultado verificable y deja como dato a completar el criterio geométrico exacto —por ejemplo, si el recorte fue central o dirigido— para no inventar una operación que los artefactos no permiten reconstruir.

La integración produjo un total de 28.277 imágenes: 16.207 de la fuente original y 12.070 propias. En lugar de modificar los archivos originales, se creó una copia unificada en data/combined/images organizada por tipo de dado. Cada nombre contiene la clase, la fuente y un hash corto, y el manifiesto relaciona la copia con su ruta original. Esta decisión preservó la trazabilidad y permitió repetir los pasos posteriores sin perder información.

| Fuente | Imágenes | Características principales |
|---|---:|---|
| Dataset descargado de Kaggle | 16.207 | Cuadros de video, alta correlación temporal, fondos y trayectorias repetidas |
| Fotografías propias, Canon PowerShot SX40 HS | 12.070 | Mayor variedad de fondos y posiciones; originales entre 2112 × 2112 y 2816 × 2112/2112 × 2816 |
| Total integrado | 28.277 | Seis tipos de dado y 60 clases tipo_resultado |

[[PLACEHOLDER:Figura 2. Mostrar una fotografía propia original, el recorte cuadrado y la versión final de 480 × 480. Agregar flechas con las dimensiones de cada etapa.|Preprocesamiento de las fotografías propias.]]

## Estandarización y preparación de las entradas

Antes de generar las particiones validé las dimensiones de todas las imágenes referenciadas por los manifiestos. De las 28.277, 28.220 ya estaban en 480 × 480 y 57 tenían otro tamaño. Implementé standardize_images.py para detectar esos casos, guardar una copia de seguridad, redimensionar la imagen y reescalar las coordenadas de las cajas presentes en CSV y JSONL. Después de ejecutar el proceso, las 28.277 imágenes quedaron en 480 × 480 y la validación automática del dataset no encontró inconsistencias de tamaño.

La estandarización a 480 × 480 no es la entrada final de la red. Durante entrenamiento y evaluación, cada imagen se convierte a RGB y se transforma mediante letterbox determinístico a 320 × 320: se conserva la relación de aspecto, se redimensiona y se agrega padding cuando hace falta. La bounding box se transforma con la misma escala y desplazamiento. Finalmente, cada canal se convierte a punto flotante y se divide por 255, por lo que los valores quedan en el intervalo [0, 1]. No se aplica una normalización adicional con media y desvío por canal.

Mantener la transformación de validación y prueba determinística fue esencial. Toda augmentación aleatoria quedó restringida al conjunto de entrenamiento. Así, la mejora de las métricas no podía provenir de alterar los ejemplos de evaluación ni de generar versiones sintéticas de ellos.

## Generación automática de bounding boxes

Después de anotar el resultado visible todavía faltaba localizar el dado. Dibujar 28.277 cajas desde cero era costoso, por lo que utilicé visión por computadora tradicional para producir una primera propuesta y reservé el trabajo manual para aceptar o corregir los casos necesarios. Cursar Introducción a Visión por Computadora en paralelo con Aprendizaje Profundo me permitió reconocer que esta etapa podía resolverse inicialmente con herramientas clásicas, sin necesitar otro modelo neuronal.

El algoritmo implementado con OpenCV combina representaciones en escala de grises y HSV, umbralización global de Otsu y adaptativa, operaciones morfológicas y búsqueda de contornos. A partir de las regiones encontradas selecciona una candidata según tamaño, forma y posición, y construye su rectángulo envolvente. Cuando la segmentación no produce una región convincente utiliza GrabCut como alternativa. El objetivo no era obtener ground truth perfecto de manera automática, sino generar una base suficientemente útil para acelerar la revisión humana.

Cada propuesta se guarda en coordenadas absolutas y normalizadas, junto con una confianza heurística y un estado auto, auto_grabcut o low_confidence. Estos campos permitieron identificar los casos potencialmente problemáticos y mantener la trazabilidad entre la propuesta automática y la caja finalmente utilizada.

La primera corrida sobre 16.207 imágenes produjo 16.206 cajas auto y una low_confidence. Al incorporar dados480 y procesar las 28.277 imágenes, el resultado fue 28.136 auto, 73 auto_grabcut y 68 low_confidence. Estos números, sin embargo, no equivalían a 28.136 cajas correctas. Una heurística puede asignar confianza alta a un fondo texturado o a una sombra, como se observa en la grilla de auditoría.

[[FIGURE:reports/dados480_bbox_review/random_bboxes_grid.jpg|Figura 3. Muestra aleatoria de propuestas automáticas sobre fotografías propias. La grilla permite observar cajas correctas y errores donde el algoritmo incluye fondo, selecciona una región equivocada o recurre a GrabCut.]]

[[PLACEHOLDER:Figura 4. Incluir un ejemplo resumido del flujo tradicional: imagen original, máscara segmentada, contorno seleccionado y bounding box propuesta.|Generación automática de una bounding box con visión por computadora tradicional.]]

## Problemas de las cajas automáticas y control de calidad

Los errores observados tenían patrones repetidos. En fondos con textura marcada, un contorno del fondo podía competir con el dado. En imágenes con sombras fuertes, dado y sombra quedaban unidos. Los objetos próximos al borde activaban reglas diseñadas originalmente para dados centrados. Algunos dados transparentes o de color parecido al fondo producían máscaras débiles. También aparecían cajas demasiado holgadas, cajas que cortaban una parte del dado y resultados de GrabCut que cubrían gran parte de la imagen.

Para no revisar las 28.277 imágenes en orden arbitrario, construí un segundo sistema de control de calidad en score_bbox_quality.py. A cada caja se le asigna un puntaje de riesgo según flags interpretables: estado low_confidence o auto_grabcut, confianza baja, área extrema, relación de aspecto rara, cercanía al borde, desplazamiento respecto del centro, densidad de bordes y contraste interno. El sistema también busca una caja interna más pequeña y plausible; si la encuentra, marca loose_box_candidate o possible_loose_box.

La primera auditoría global, cuando solamente 67 filas habían sido revisadas manualmente, detectó 3.715 candidatas con riesgo mayor o igual a 30. Las 800 primeras se ordenaron de peor a mejor: 777 tenían prioridad alta y 23 pertenecían al resto de las candidatas priorizadas. Esta estrategia convirtió una tarea masiva en un proceso dirigido por riesgo. El criterio de revisión fue comenzar por las peores bounding boxes de acuerdo con las flags, corregirlas, regenerar el ranking y repetir.

Para evitar que una caja ya revisada siguiera desplazando casos pendientes, la flag already_manual resta prioridad. Este mecanismo explica por qué los resúmenes de QA cambian a medida que avanza la curación: el puntaje no pretende medir una verdad absoluta, sino administrar el orden de trabajo.

[[PLACEHOLDER:Figura 5. Incluir una captura del editor OpenCV. Señalar la caja automática roja, la caja efectiva verde, el identificador de imagen, la clase y las flags de riesgo.|Interfaz de revisión manual de bounding boxes.]]

## Corrección manual y trazabilidad

Implementé un editor interactivo con OpenCV. La caja automática se muestra en rojo y la efectiva en verde. Con el mouse se dibuja una caja nueva y mediante el teclado se puede aceptar la actual, guardar una corrección, marcarla como mala o dudosa, volver a la propuesta automática o eliminar un override. El editor permite filtrar por fuente, clase, estado o lista priorizada.

Las correcciones no sobrescriben el CSV automático. Se guardan en manual_bbox_overrides.csv y después se materializa bboxes_reviewed.csv. De esta forma se conserva la propuesta original, la decisión manual, el estado de revisión y la caja usada para entrenar.

El manifiesto que alimentó al modelo final fue generado cuando había 9.890 cajas manuales. Dentro de ese snapshot, 7.889 correspondían a entrenamiento, 1.025 a validación y 976 a prueba. La revisión continuó después de entrenar: el archivo actual de overrides contiene 13.002 decisiones manuales, 6.465 marcadas corrected y 6.537 marcadas ok. Esta diferencia temporal es importante. Los resultados finales presentados más adelante corresponden al snapshot de 9.890 cajas, no a las 13.002 revisiones actuales. Para aprovechar todas las correcciones habría que regenerar los manifiestos y volver a entrenar.

## Agrupamiento visual y partición sin fuga

La división original train/valid no era adecuada porque las imágenes parecían provenir de cuadros de video. Imágenes consecutivas comparten fondo, iluminación y posición, y en algunos casos solamente cambian unos píxeles. Si cuadros que inferí como pertenecientes a una misma secuencia aparecen en entrenamiento y validación, una métrica alta puede reflejar memorización.

En una primera reformulación calculé dHash, un hash perceptual que resume cambios de intensidad entre píxeles vecinos. Las distancias de Hamming entre hashes permitieron detectar pares casi idénticos. Sin embargo, los grupos conectados por similitud podían crecer por transitividad y unir secuencias extensas. Para los cuadros de Kaggle utilicé como unidad la secuencia inferida y validada manualmente, almacenada en el campo source_clip_id. A pesar del nombre técnico del campo, no era metadata provista por el dataset, sino la anotación de agrupamiento construida durante el proyecto. Cada grupo debía permanecer en una única partición.

Después de incorporar las fotografías propias, el agrupamiento se refinó sobre el recorte de cada bounding box. Se combinaron dHash del crop, distancia de color y reglas diferentes según la fuente. Los cuadros asignados a una misma secuencia inferida permanecen juntos; las fotografías propias visualmente similares forman visual_batch_id. Ese identificador se usa como split_group_id.

El dataset final se separó de manera estratificada por las 60 clases, pero asignando grupos completos. Se reservaron aproximadamente 15 % para validación y 15 % para prueba. El resultado fue 22.517 imágenes de entrenamiento, 2.885 de validación y 2.875 de prueba, con cero grupos compartidos entre las tres particiones.

| Partición | Imágenes | Grupos | Cajas manuales en el snapshot | Fuente original | Fotografías propias |
|---|---:|---:|---:|---:|---:|
| Entrenamiento | 22.517 | 724 | 7.889 | 16.119 | 6.398 |
| Validación | 2.885 | 2.426 | 1.025 | 87 | 2.798 |
| Prueba | 2.875 | 2.449 | 976 | 1 | 2.874 |

Decidí utilizar principalmente las fotografías propias para validación y prueba porque presentan mayor variedad de fondos, ángulos, posiciones e iluminación que las imágenes del dataset de Kaggle, cuyas secuencias eran más repetitivas. De esta manera, la evaluación se concentra en ejemplos visualmente más variados y más cercanos a las condiciones en las que se espera utilizar el detector.

[[PLACEHOLDER:Figura 6. Incorporar un diagrama de los grupos visuales y la partición: imágenes similares conectadas, cada componente asignado completamente a train, valid o test. Agregar la verificación de solapamiento igual a cero.|Construcción del split sin fuga visual.]]

## Desbalance de clases

El dataset no está balanceado. En entrenamiento, d20 aporta 6.087 imágenes y d4 aporta 2.232. A nivel de clase combinada, la clase más frecuente es d6_1 con 1.064 ejemplos y la menos frecuente es d20_19 con 95; la relación es aproximadamente 11,2 a 1. Además, los soportes de validación varían entre 15 y 175 imágenes por clase.

La solución aplicada fue parcial. El split y los subconjuntos de búsqueda se construyeron de forma estratificada, garantizando representación de las 60 clases. La selección del mejor checkpoint incluyó F1 macro y se calcularon F1 macro, F1 ponderado y balanced accuracy para que las clases grandes no ocultaran por completo el rendimiento de las pequeñas. Sin embargo, el entrenamiento final no usó un sampler balanceado, pesos por clase, focal loss ni una augmentación condicionada por frecuencia. El Cross Entropy asignó el mismo peso a todas las observaciones, de modo que las clases frecuentes tuvieron mayor influencia acumulada.

Esta distinción debe quedar explícita: el desbalance se controló en la partición y la evaluación, pero no quedó resuelto en la función de pérdida. Es uno de los aspectos principales a mejorar en un reentrenamiento futuro. Una continuación razonable sería comparar re-muestreo, ponderación por frecuencia efectiva [11] o focal loss, siempre midiendo si mejoran las clases raras sin degradar localización.

[[PLACEHOLDER:Figura 7. Agregar un gráfico de barras con las 60 clases de entrenamiento, ordenadas por cantidad, destacando d6_1 = 1.064 y d20_19 = 95.|Distribución de clases y desbalance.]]

## Augmentación de datos y compositing

La augmentación se diseñó para impedir que la red memorizara centro, fondo, escala e iluminación. Albumentations se utilizó porque permite transformar de forma consistente imagen y bounding box y funciona como regularización implícita [9]. En entrenamiento se aplicaron transformaciones geométricas moderadas: escala entre 0,85 y 1,15, traslación de hasta 8 %, rotación de ±12°, shear de ±4° y perspectiva leve. También se usaron cambios de brillo y contraste, HSV, motion blur, ruido gaussiano y compresión JPEG. No se activaron flips horizontales o verticales, ya que una reflexión puede alterar la interpretación de dígitos como 6 y 9.

Además de estas transformaciones, implementé compositing. Se recorta el dado usando su bbox, se estima una máscara aproximada, se aplica escala, rotación y perspectiva, y se pega en una posición aleatoria sobre un fondo nuevo con sombra y suavizado de contacto. La caja se recalcula a partir de la máscara transformada. En la configuración final, esta rama se ejecuta con probabilidad 0,35.

Cuando se selecciona compositing, el 90 % de los fondos se toma del Describable Textures Dataset de Oxford y el resto se genera proceduralmente. DTD contiene 5.640 imágenes de 47 categorías de textura capturadas en condiciones naturales [10]. Los fondos no se usan como etiquetas ni se incorporan a validación: solamente aumentan la diversidad visual de entrenamiento. Si DTD no está disponible, el código puede producir fondos sólidos, gradientes, papel, ruido, madera sintética o franjas.

La máscara del dado no es una segmentación manual perfecta. Puede conservar un borde del fondo original, sobre todo cuando la bbox era holgada o el dado tenía transparencia. Por eso se auditó una grilla de muestras antes de entrenar y se mantuvo la proporción sintética en 35 %, en lugar de reemplazar todo el conjunto real.

[[FIGURE:reports/augmentation_samples/augmentation_samples_grid.jpg|Figura 8. Ejemplos de compositing con fondos DTD y procedurales. Las cajas verdes se recalculan después de transformar y pegar el dado.]]

## Diseño de la arquitectura

El modelo final es un detector single-stage YOLO-like. La motivación de YOLO es resolver localización y clasificación en una única red evaluada sobre la imagen completa [1]. En este proyecto esa idea se simplificó para una sola instancia principal: no hay anchors, matching entre múltiples objetos ni Non-Maximum Suppression. En cada uno de los tres mapas de detección se marca como positiva la celda que contiene el centro del único dado y, durante inferencia, se conserva la predicción con mayor producto entre objectness y probabilidad de clase.

La entrada es RGB de 320 × 320. El modelo tiene 10.186.595 parámetros entrenables, 33 convoluciones, 30 BatchNorm y activación SiLU. No utiliza pooling: la reducción espacial se realiza mediante convoluciones de stride 2, que permiten aprender el submuestreo.

El backbone comienza con un stem de 32 canales y atraviesa etapas de 64, 128, 256 y 512 canales. Dentro de las etapas se usan bloques residuales con una convolución 1 × 1, una 3 × 3 y una conexión skip. Las conexiones residuales facilitan la optimización de redes profundas al permitir que el bloque aprenda una corrección respecto de la identidad [2]. Las etapas fueron inspiradas en Darknet/CSP; CSPNet propone reorganizar el flujo de gradientes para evitar información duplicada y reducir costo [3], aunque la implementación local es una versión reducida y no una réplica completa de una arquitectura publicada.

El neck combina una ruta FPN top-down y una ruta PAN bottom-up. FPN agrega información semántica profunda a mapas de mayor resolución mediante conexiones laterales [4]. PANet acorta el camino de las señales de localización desde capas poco profundas hacia niveles superiores [5]. La combinación es adecuada porque el dado puede ocupar desde una porción pequeña hasta gran parte de la imagen.

Se producen mapas de 40 × 40, 20 × 20 y 10 × 10. Cada celda emite 65 números: cuatro parámetros de caja, un logit de objectness y 60 logits de clase. En total hay 2.100 celdas candidatas por imagen. Las coordenadas del centro se expresan dentro de la celda mediante sigmoide; ancho y alto también se normalizan con sigmoide. La cabeza seleccionada es la de mayor score = objectness × probabilidad de la clase más probable.

| Componente | Salida para entrada 320 × 320 | Función |
|---|---|---|
| Entrada | 320 × 320 × 3 | Imagen RGB normalizada en [0, 1] |
| Stem convolucional | 160 × 160 × 32 | Extracción inicial de características y primer submuestreo |
| Backbone, stage 2 | 80 × 80 × 64 | Características de alta resolución |
| Backbone, stage 3 | 40 × 40 × 128 | Detalle espacial fino |
| Backbone, stage 4 | 20 × 20 × 256 | Escala intermedia |
| Backbone, stage 5 | 10 × 10 × 512 | Contexto semántico profundo |
| Neck FPN/PAN | 40 × 40 × 128; 20 × 20 × 256; 10 × 10 × 256 | Fusión multiescala |
| Heads | 40 × 40 × 65; 20 × 20 × 65; 10 × 10 × 65 | Caja, objectness y clase combinada |

[[FIGURE:reports/model_architecture/yololike_dice_architecture.png|Figura 9. Diagrama del detector YOLO-like implementado. El esquema fue generado durante una etapa anterior y su recuadro de optimización muestra LR = 1e-3; la corrida final mantuvo la arquitectura pero utilizó LR = 5e-4.]]

## Función de pérdida

La red produce tres mapas de detección con distinta resolución: 40 × 40, 20 × 20 y 10 × 10. En cada uno se localiza la celda que contiene el centro de la bbox real. Esa celda aprende caja y clase; todas las celdas aprenden objectness, con objetivo uno en la positiva y cero en el resto. Se repite la asignación en los tres mapas para que el modelo disponga de predicciones construidas a partir de diferentes niveles de detalle y contexto. La pérdida total es:

L = 5 L_bbox + 1 L_obj + 1 L_clase.

L_bbox usa Generalized Intersection over Union. IoU mide la intersección dividida por la unión, pero su gradiente es problemático cuando dos cajas no se superponen. GIoU incorpora el rectángulo envolvente y permite optimizar también en ese caso [6]. L_obj es Binary Cross Entropy sobre el logit de objectness. L_clase es Cross Entropy sobre las 60 clases combinadas.

La simplificación es coherente con una instancia por imagen, pero tiene consecuencias. Cada objeto produce tres celdas positivas —una por escala— y miles de negativas de objectness. No hay asignación especializada por tamaño: las tres escalas deben aprender el mismo objeto. Tampoco existe una clase de fondo dentro del clasificador, porque el fondo se representa mediante objectness igual a cero.

## Optimizador, regularización y selección del modelo

El entrenamiento final utilizó AdamW con learning rate inicial 5 × 10^-4 y weight decay 5 × 10^-4. AdamW desacopla el decaimiento de pesos de la actualización adaptativa, lo que evita confundirlo con una penalización L2 aplicada dentro del gradiente [7]. El learning rate siguió CosineAnnealingLR con mínimo 10^-5.

El batch size fue 16 y la norma del gradiente se limitó a 10 para reducir actualizaciones inestables. La configuración permitía hasta 300 épocas, pero early stopping detuvo el entrenamiento después de 15 épocas sin mejorar el score primario. Se fijó la semilla 42 y el entrenamiento se ejecutó en el entorno del proyecto con GPU NVIDIA GeForce GTX 1660 SUPER.

Las técnicas de regularización efectivamente activas fueron:

- Weight decay de AdamW.

- Batch Normalization después de 30 convoluciones. Además de estabilizar la optimización, BatchNorm puede actuar como regularizador [8].

- Augmentación geométrica y fotométrica.

- Compositing con fondos DTD y procedurales.

- Early stopping basado en validación.

- Arquitectura convolucional compacta y compartida entre localización y clasificación.

También se probaron dropout y label smoothing en la búsqueda de hiperparámetros. La mejor configuración corta usó dropout 0 y label smoothing 0, por lo que ambos quedaron desactivados en el modelo final. El archivo YAML conserva warmup_epochs: 3, pero la implementación actual del entrenador no aplica una fase de warm-up: el scheduler coseno comienza desde la primera época. Por reproducibilidad, no se considera warm-up como técnica utilizada.

Para elegir los hiperparámetros realicé un grid search de 14 corridas. Todas utilizaron la misma semilla, el 25 % estratificado del conjunto de entrenamiento, validación completa, 20 épocas como máximo y la misma estrategia de augmentación, con probabilidad de compositing 0,35 sobre fondos simples y sin DTD. Se variaron learning rate, weight decay, dropout, label smoothing y el peso de la pérdida de bbox. La tabla está ordenada por el mejor score de validación de cada corrida.

| Posición | Learning rate | Weight decay | Dropout | Label smoothing | Peso bbox | Mejor score |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5e-4 | 5e-4 | 0 | 0 | 5 | 0,2282 |
| 2 | 1e-3 | 1e-4 | 0 | 0 | 5 | 0,2047 |
| 3 | 1e-3 | 5e-4 | 0 | 0,10 | 5 | 0,2039 |
| 4 | 1e-3 | 5e-4 | 0,05 | 0,05 | 5 | 0,1983 |
| 5 | 1e-3 | 5e-4 | 0 | 0,05 | 5 | 0,1926 |
| 6 | 1e-3 | 5e-4 | 0 | 0 | 5 | 0,1921 |
| 7 | 1e-3 | 5e-4 | 0,20 | 0 | 5 | 0,1911 |
| 8 | 1e-3 | 5e-4 | 0,10 | 0,05 | 5 | 0,1903 |
| 9 | 1e-3 | 5e-4 | 0 | 0 | 3 | 0,1878 |
| 10 | 1e-3 | 5e-4 | 0,05 | 0 | 5 | 0,1858 |
| 11 | 1e-3 | 5e-4 | 0,10 | 0 | 5 | 0,1834 |
| 12 | 1e-3 | 1e-3 | 0 | 0 | 5 | 0,1833 |
| 13 | 1e-3 | 5e-4 | 0 | 0 | 7 | 0,1813 |
| 14 | 2e-3 | 5e-4 | 0 | 0 | 5 | 0,1707 |

La combinación ganadora obtuvo map50:95_proxy 0,2904, F1 macro de clase 0,1006 y F1 macro de tipo 0,3589 en el experimento reducido. El grid mostró que la mayor mejora provino de reducir el learning rate de 1e-3 a 5e-4. Dropout y label smoothing no aportaron una mejora consistente en estas corridas, mientras que el peso de bbox igual a 5 superó a las variantes 3 y 7. Por este motivo la corrida final utilizó learning rate 5e-4, weight decay 5e-4, dropout 0, label smoothing 0 y peso de bbox 5, pero ya sobre el 100 % del entrenamiento revisado y con fondos mixtos y DTD.

El checkpoint no se eligió por train loss. El score primario de validación fue:

score = 0,40 mAP50:95_proxy + 0,40 F1_macro_clase + 0,20 F1_macro_tipo.

La inclusión de F1 macro buscó que el desbalance no quedara oculto y la combinación con localización evitó seleccionar un clasificador que acertara la etiqueta pero ubicara mal el dado.

| Hiperparámetro final | Valor |
|---|---:|
| Épocas máximas | 300 |
| Épocas ejecutadas | 132 |
| Mejor época | 117 |
| Batch size | 16 |
| Optimizador | AdamW |
| Learning rate inicial | 0,0005 |
| Learning rate mínimo | 0,00001 |
| Weight decay | 0,0005 |
| Scheduler | CosineAnnealingLR |
| Paciencia de early stopping | 15 |
| Gradient clipping | norma máxima 10 |
| Probabilidad de compositing | 0,35 |
| Probabilidad de textura DTD dentro del compositing | 0,90 |
| Dropout | 0 |
| Label smoothing | 0 |

## Curvas de aprendizaje del entrenamiento final

La train loss cayó de 4,6805 en la época 1 a 1,4541 en la 10, 0,7309 en la 50 y 0,5034 en la 132. La IoU media de validación pasó de 0,4677 a aproximadamente 0,636. La proporción de cajas con IoU mayor o igual a 0,50 creció rápidamente y se estabilizó alrededor de 0,71. La clasificación continuó mejorando después de que la localización alcanzó esa meseta.

El mejor score apareció en la época 117. Aunque la train loss siguió bajando hasta la época 132, validación no mejoró de forma sostenida y early stopping finalizó la corrida. Esta separación entre menor error de entrenamiento y mejor desempeño de validación es consistente con el comienzo de sobreajuste y justifica conservar best.pt en lugar de last.pt.

[[PLACEHOLDER:Figura 10. Insertar las curvas de runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/training_curves.png. Para mantener legibilidad en el informe, dividir la figura vertical en tres paneles: pérdida y localización; accuracies; F1 macro y balanced accuracy. Marcar la época 117 y el early stopping en 132.|Curvas de aprendizaje del modelo final.]]

## Métricas y criterio de evaluación

En cada imagen el modelo devuelve una única caja y una única clase. La IoU media cuantifica la superposición entre caja predicha y real. ap50_proxy es la fracción de imágenes cuya IoU es al menos 0,50. map50_95_proxy promedia esa fracción para umbrales 0,50, 0,55, ..., 0,95.

Estas métricas se denominan proxy porque no construyen curvas precisión-recall, no integran Average Precision por clase y no evalúan múltiples detecciones. Por lo tanto, no son equivalentes a mAP de COCO. Son apropiadas para comparar las corridas internas de este problema de una predicción y un objeto por imagen, pero deben citarse con el sufijo proxy.

Las accuracies estrictas exigen dos condiciones: IoU mayor o igual a 0,50 y etiqueta correcta. class accuracy usa la clase combinada; type accuracy compara el tipo; face accuracy compara el número visible. También calculé métricas de clasificación sin condicionar por IoU para separar dos fuentes de error. Esta segunda lectura responde qué etiqueta asignó la red aunque la caja no alcanzara el umbral, mientras que la primera evalúa el sistema de detección completo.

# Resultados obtenidos y aportes

## Resultado del último modelo entrenado

La corrida final utilizó 22.517 imágenes de entrenamiento y 2.885 de validación. Se ejecutaron 132 épocas en 197,44 minutos, aproximadamente 3 horas y 17 minutos. El mejor checkpoint fue el de la época 117 y obtuvo score primario 0,5005.

| Métrica de validación | Resultado |
|---|---:|
| IoU media | 0,6366 |
| IoU mediana | 0,7118 |
| ap50_proxy | 0,7168 |
| map50:95_proxy | 0,4272 |
| Accuracy estricta de clase combinada, con IoU ≥ 0,50 | 0,4173 |
| Accuracy estricta de tipo, con IoU ≥ 0,50 | 0,6600 |
| Accuracy estricta de cara, con IoU ≥ 0,50 | 0,4291 |
| Accuracy de clase sin condicionar por IoU | 0,5927 |
| Accuracy de tipo sin condicionar por IoU | 0,9075 |
| Accuracy de cara sin condicionar por IoU | 0,6111 |
| F1 macro de clase sin condicionar por IoU | 0,5484 |
| F1 macro de tipo sin condicionar por IoU | 0,8765 |
| F1 macro de cara sin condicionar por IoU | 0,5191 |

La diferencia entre 90,75 % de acierto de tipo sin exigir IoU y 66,00 % en la métrica estricta muestra que el tipo de dado se reconoce con bastante robustez cuando se analiza aisladamente, pero una parte importante de esos aciertos queda invalidada por localización insuficiente. Algo similar ocurre con la clase completa: 59,27 % de clasificación aislada se reduce a 41,73 % al exigir una caja con IoU ≥ 0,50.

El 71,68 % de las imágenes tuvo IoU ≥ 0,50 y 93 predicciones no tuvieron superposición con la caja real. Estos casos de IoU cero, junto con las cajas cercanas al umbral, explican una porción sustancial de la brecha entre métricas de clasificación aislada y detección completa.

Los resultados disponibles corresponden a validación. Aunque existe un manifiesto de prueba con 2.875 imágenes, el repositorio no contiene una evaluación final de best.pt sobre ese conjunto. En consecuencia, no presento validación como si fuera test. El conjunto de prueba permanece disponible para una medición final independiente después de congelar definitivamente datos, cajas y modelo.

## Resultados por tipo de dado

| Tipo real | Imágenes | IoU media | ap50_proxy | Clase estricta | Tipo estricto | Cara estricta |
|---|---:|---:|---:|---:|---:|---:|
| d4 | 105 | 0,5377 | 0,5905 | 0,0952 | 0,3238 | 0,1714 |
| d6 | 128 | 0,7356 | 0,9063 | 0,5938 | 0,8516 | 0,6172 |
| d8 | 374 | 0,6458 | 0,7246 | 0,5374 | 0,7032 | 0,5401 |
| d10 | 647 | 0,6915 | 0,7883 | 0,3524 | 0,6739 | 0,3725 |
| d12 | 759 | 0,6026 | 0,6772 | 0,4190 | 0,6535 | 0,4229 |
| d20 | 872 | 0,6190 | 0,6823 | 0,4255 | 0,6491 | 0,4323 |

d6 fue el tipo más sólido, con IoU media 0,7356 y 85,16 % de acierto estricto de tipo. d4 fue el caso más débil: solamente 32,38 % de acierto estricto de tipo y 9,52 % de clase combinada. La matriz de confusión muestra que 41 de los 105 d4 fueron clasificados como d8. La similitud de siluetas triangulares bajo ciertas perspectivas, el bajo soporte de validación y el cambio de dominio pueden contribuir a este error.

[[FIGURE:runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/confusion_matrix_type.png|Figura 11. Matriz de confusión por tipo sin condicionar por IoU. La diagonal es alta para d6, d8, d10, d12 y d20; el principal problema por tipo es la confusión d4 → d8.]]

## Análisis de errores de clase y localización

Las confusiones más frecuentes conservan el tipo pero cambian el número. Los pares dominantes fueron d12_5 → d12_6 en 106 imágenes, d10_9 → d10_6 en 83, d12_5 → d12_3 en 59, d10_3 → d10_7 en 39 y d12_8 → d12_6 en 35. En dados con muchas caras, varios números aparecen simultáneamente y la perspectiva puede hacer que el modelo atienda a una cara secundaria.

Entre errores de tipo, los más frecuentes fueron d10 → d20 con 59 casos, d20 → d12 con 42 y d4 → d8 con 41. d10 y d20 comparten forma aproximadamente trapezoidal o triangular en algunos encuadres; d12 y d20 son ambos poliédricos y pueden ocupar pocos píxeles; d4 y d8 pueden proyectar siluetas triangulares.

La grilla de peores errores contiene ejemplos donde la clase es correcta pero la caja tiene IoU cero. Esto indica que el máximo score puede provenir de una celda que clasificó bien el contexto global pero decodificó una caja desplazada o degenerada. También aparecen casos de dados pequeños, próximos al borde, parcialmente cortados, oscuros o sobre fondos con estructura repetitiva.

[[FIGURE:runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/validation_errors_grid.jpg|Figura 12. Ejemplos de errores de validación ordenados por severidad. La leyenda de cada celda indica clase real, predicción, score e IoU.]]

[[PLACEHOLDER:Figura 13. Incluir cuatro ejemplos grandes: clase y bbox correctas; clase correcta con bbox incorrecta; bbox correcta con cara incorrecta; tipo incorrecto. Dibujar ground truth en verde y predicción en naranja.|Taxonomía visual de errores.]]

## Aportes del proyecto

El principal aporte fue construir un pipeline completo y reproducible para una tarea de detección específica, en lugar de limitarse a entrenar un modelo sobre etiquetas ya disponibles. El repositorio conserva manifiestos, hashes, fuentes, tamaños, cajas automáticas, overrides manuales, grupos visuales, configuraciones y checkpoints. Esta trazabilidad permite saber qué datos alimentaron cada etapa y evita confundir el estado actual de la curación con el snapshot usado por el modelo final.

También se desarrollaron herramientas reutilizables: generación automática de cajas con OpenCV, ranking de riesgo, editor manual, agrupamiento por similitud perceptual, construcción de splits, validación de fugas, augmentación con compositing, análisis de tamaños de cajas, búsqueda de hiperparámetros, evaluación, predicción sobre imagen y video y una interfaz Streamlit.

Desde el punto de vista de aprendizaje profundo, el proyecto demuestra una separación clara entre localización y clasificación. La red reconoce el tipo de dado con 90,75 % de accuracy cuando se ignora el umbral de caja, pero el sistema estricto baja a 66,00 %. Esta lectura evita atribuir todos los errores a la clasificación y orienta las mejoras hacia la decodificación y la supervisión de cajas.

## Limitaciones y trabajo futuro

La primera limitación es que las métricas mAP son proxies y no AP estándar. Una evaluación futura debería usar TorchMetrics o el evaluador COCO, aun si se mantiene una sola instancia por imagen, para construir curvas precisión-recall por clase.

La segunda es temporal: después del entrenamiento final la revisión manual creció de 9.890 a 13.002 cajas. El próximo modelo debería regenerar grupos y manifiestos con esas 3.112 decisiones adicionales y volver a medir desde cero.

La tercera es el desbalance. Faltan comparaciones controladas con muestreo balanceado, pesos de clase, focal loss o Class-Balanced Loss [11]. También conviene generar augmentación extra para clases raras en lugar de aplicar la misma probabilidad a todas.

La cuarta es la asignación multiescala. El objeto se marca como positivo en las tres escalas, sin elegir la más adecuada por tamaño. Se podría comparar una asignación por área, IoU o centerness y revisar la parametrización de ancho y alto, especialmente para reducir los 93 casos de IoU cero.

La quinta es la evaluación externa. El test debe ejecutarse una sola vez con el checkpoint congelado. También sería útil recolectar un conjunto pequeño completamente nuevo, tomado después del desarrollo, para medir generalización real sin decisiones de curación influenciadas por los resultados.

Finalmente, la restricción de un dado por imagen permitió una arquitectura simple, pero limita el uso en escenas con varios dados. Extender el sistema requeriría múltiples asignaciones, supresión de duplicados y evaluación de precisión-recall. Esa ampliación debería hacerse después de consolidar el caso de una instancia y no mezclarse con las conclusiones actuales.

## Conclusión

El proyecto logró implementar desde cero un detector YOLO-like capaz de localizar y clasificar dados poliédricos en 60 clases combinadas. La construcción del dataset fue tan relevante como el entrenamiento: se integraron 28.277 imágenes, se estandarizaron tamaños, se generaron cajas con métodos clásicos, se priorizaron errores con flags, se corrigieron miles de etiquetas y se construyó una partición sin fuga visual.

El modelo final alcanzó IoU media 0,6366, ap50_proxy 0,7168 y map50:95_proxy 0,4272 sobre validación. La clasificación aislada de tipo llegó a 90,75 %, mientras que la métrica estricta de tipo fue 66,00 %. Por lo tanto, el sistema aprendió representaciones útiles del tipo de dado, pero todavía tiene margen de mejora en localización y lectura fina de la cara.

Más allá de una única cifra, el resultado más importante es un proceso auditable. Los errores pueden rastrearse a la fuente, la caja, el grupo visual, la augmentación y la salida del modelo. Esa infraestructura deja preparado el camino para reentrenar con las nuevas correcciones manuales, evaluar sobre test y comparar técnicas de balance y asignación de cajas de manera controlada.

# Referencias

[1] Redmon, J.; Divvala, S.; Girshick, R.; Farhadi, A. “You Only Look Once: Unified, Real-Time Object Detection”. CVPR, 2016. https://arxiv.org/abs/1506.02640

[2] He, K.; Zhang, X.; Ren, S.; Sun, J. “Deep Residual Learning for Image Recognition”. CVPR, 2016. https://arxiv.org/abs/1512.03385

[3] Wang, C.-Y. et al. “CSPNet: A New Backbone that can Enhance Learning Capability of CNN”. 2019. https://arxiv.org/abs/1911.11929

[4] Lin, T.-Y. et al. “Feature Pyramid Networks for Object Detection”. CVPR, 2017. https://arxiv.org/abs/1612.03144

[5] Liu, S.; Qi, L.; Qin, H.; Shi, J.; Jia, J. “Path Aggregation Network for Instance Segmentation”. CVPR, 2018. https://arxiv.org/abs/1803.01534

[6] Rezatofighi, H. et al. “Generalized Intersection over Union: A Metric and A Loss for Bounding Box Regression”. CVPR, 2019. https://arxiv.org/abs/1902.09630

[7] Loshchilov, I.; Hutter, F. “Decoupled Weight Decay Regularization”. ICLR, 2019. https://arxiv.org/abs/1711.05101

[8] Ioffe, S.; Szegedy, C. “Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift”. ICML, 2015. https://arxiv.org/abs/1502.03167

[9] Buslaev, A. et al. “Albumentations: Fast and Flexible Image Augmentations”. 2018. https://arxiv.org/abs/1809.06839

[10] Cimpoi, M.; Maji, S.; Kokkinos, I.; Mohamed, S.; Vedaldi, A. “Describing Textures in the Wild”. CVPR, 2014. https://www.robots.ox.ac.uk/~vgg/data/dtd/

[11] Cui, Y.; Jia, M.; Lin, T.-Y.; Song, Y.; Belongie, S. “Class-Balanced Loss Based on Effective Number of Samples”. CVPR, 2019. https://arxiv.org/abs/1901.05555

# Anexo: espacios sugeridos para material adicional

[[PLACEHOLDER:Anexo A. Completar el nombre y la URL exacta del dataset descargado de Kaggle, su licencia y la fecha de descarga. Este dato no está versionado en el repositorio.|Ficha de procedencia del dataset externo.]]

[[PLACEHOLDER:Anexo B. Incorporar una tabla o captura con el protocolo fotográfico: distancia aproximada, iluminación, fondos, modo de cámara y criterio usado para decidir la cara visible.|Protocolo de captura con Canon PowerShot SX40 HS.]]

[[PLACEHOLDER:Anexo C. Insertar la matriz de confusión de 60 clases disponible en runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/confusion_matrix_class60.png. Se recomienda página apaisada o tamaño A3 por legibilidad.|Matriz de confusión completa.]]

[[PLACEHOLDER:Anexo D. Agregar una captura de la aplicación Streamlit o de predict_video.py mostrando bounding box, tipo, resultado y confianza sobre una imagen o secuencia no usada durante el desarrollo.|Demostración de inferencia.]]
