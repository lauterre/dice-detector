# Guía de estudio del detector de dados y aprendizaje profundo

Esta guía reúne el recorrido del proyecto, sus decisiones, los fundamentos de aprendizaje profundo y las preguntas que conviene poder responder en la defensa. Es material para entender y repasar, no un discurso para memorizar. Los números corresponden a la corrida final y a su evaluación guardada en el repositorio.

No se dispone aquí del programa de la materia. La parte teórica cubre los fundamentos centrales relacionados con el trabajo y un repaso complementario de otras familias de modelos; no pretende reemplazar el temario de la cátedra.

## Cómo usar esta guía

- **Primera lectura:** seguir las secciones 1 a 12. Reconstruyen el proyecto y explican cómo funciona.
- **Repaso de teoría:** estudiar las secciones 13 a 15, relacionando cada concepto con una decisión concreta.
- **Antes de exponer:** leer las secciones 16 y 19. Contienen preguntas y una síntesis breve.
- **Si aparece una duda técnica:** usar el mapa de archivos de la sección 18 para consultar la implementación.

La regla para responder es: explicar qué hice, para qué sirve y hasta dónde lo comprobé. Un fundamento razonable no demuestra que una configuración sea óptima.

## 1 El proyecto en dos minutos

El objetivo fue construir un modelo que reciba una imagen, localice un dado principal y reconozca su tipo y resultado. Para eso se reunieron imágenes de Kaggle y fotografías propias, se anotaron los resultados, se generaron y revisaron bounding boxes, y se separaron grupos de imágenes similares entre entrenamiento, validación y test.

El detector es una red convolucional propia, inspirada en la idea de detección unificada de YOLO. Se entrenó desde cero en PyTorch. Comparte un extractor de características, combina tres resoluciones internas y produce candidatos con caja, objectness y clase. La inferencia conserva una única candidata global.

Se eligieron hiperparámetros mediante una búsqueda de 14 configuraciones. El entrenamiento final usó todos los datos de train y compositing con fondos DTD. Validación seleccionó el checkpoint de la época 117. La corrida terminó en la 132 por early stopping.

En test, el sistema acertó simultáneamente clase y localización en 1.260 de 2.875 imágenes, un **43,83 %**, con IoU mínima de 0,50. El tipo sin exigir localización alcanzó **90,16 %**, pero eso no equivale a resolver toda la tarea. El trabajo incluye una demo local sobre video o cámara y un análisis de errores y limitaciones.

### Qué se considera la salida

Una etiqueta como `d20_13` significa tipo d20 y resultado 13. Los seis tipos son d4, d6, d8, d10, d12 y d20. Hay `4 + 6 + 8 + 10 + 12 + 20 = 60` combinaciones válidas.

Una clase conjunta evita generar pares incompatibles entre tipo y resultado. A cambio, reparte los ejemplos entre 60 categorías y no impone explícitamente una jerarquía entre ambas variables. No se demostró que sea superior a dos cabezas separadas o a un sistema de dos etapas.

### Alcance real

El problema implementado supone **un dado principal por imagen**. No se entrenó una solución general para contar varios dados ni para rechazar imágenes sin dado. Entrenar desde cero fue parte del objetivo formativo, no una prueba de superioridad frente a transferencia de aprendizaje.

## 2 Construcción del dataset

### Origen y etiquetas

| Fuente | Imágenes | Información relevante |
| --- | ---: | --- |
| Kaggle | 16.207 | La fuente aportaba el tipo. El resultado se anotó manualmente. Hay imágenes visualmente muy similares. |
| Fotografías propias | 12.070 | Cámara Canon PowerShot SX40 HS. Más variedad de fondos, ángulos y posiciones. |
| Total | 28.277 | Una clase combinada y una caja por imagen utilizada en el detector. |

No se conocían los identificadores originales de los videos de Kaggle. Se infirieron grupos de imágenes relacionadas mediante herramientas de visión por computadora y validación manual. Que un campo del manifiesto se llame `source_clip_id` no convierte esa inferencia en metadatos originales del video.

Los manifiestos relacionan cada archivo con su clase, dimensiones, caja, procedencia y grupo de partición. Los hashes ayudan a identificar contenido y similitud; no reemplazan la inspección semántica de las etiquetas.

### Cuatro operaciones que no hay que confundir

1. **Preparación de las fotografías:** selección, encuadre o recorte previo y almacenamiento del conjunto preparado. No es una operación que la red aprenda. No atribuirle un algoritmo universal de recorte si el procedimiento original no quedó registrado para todas las fotos.
2. **Estandarización de archivos:** tamaño de trabajo de 480 × 480. Las 57 imágenes especiales de Kaggle se redimensionaron directamente a ese tamaño.
3. **Entrada del detector:** adaptación a 320 × 320 mediante letterbox, con transformación coherente de la bbox, conversión RGB y división por 255.
4. **Recorte para compositing:** extracción de una región alrededor del dado para crear una variante de entrenamiento sobre otro fondo. Esto no significa que el detector reciba solamente el recorte del dado en inferencia.

Dividir por 255 lleva las intensidades a [0,1]. **No equivale a estandarizar por media y desvío estándar.** El tensor que entra a las convoluciones tiene formato `batch × canales × alto × ancho`.

### Letterbox y coordenadas

Para una imagen de ancho W y alto H, con entrada cuadrada S:

```text
r = min(S/W, S/H)
ancho_nuevo ≈ rW
alto_nuevo  ≈ rH
x_nuevo = r x_original + padding_x
y_nuevo = r y_original + padding_y
```

El padding completa el cuadrado sin deformar la proporción. En inferencia se invierte esa transformación para dibujar la caja sobre la imagen original. El redondeo al tamaño entero y el recorte a límites de imagen forman parte de la implementación.

**Ejemplo didáctico:** si una imagen ya es 480 × 480, pasar a 320 × 320 implica escala 2/3 y no necesita padding. Una coordenada x = 150 pasa a x = 100.

### Sincronización de imágenes y anotaciones

La caja debe estar expresada en el mismo sistema de coordenadas que la imagen física. De las 57 imágenes especiales, 41 cajas manuales ya estaban en coordenadas de 480 × 480 y se conservaron. Se reescalaron 16 cajas: 15 de train y una de test.

Los manifiestos actuales están sincronizados. El checkpoint ya entrenado conserva el efecto de los datos históricos: corregir un CSV o JSONL no modifica sus pesos. No se midió el impacto de aquellas 15 cajas de entrenamiento mediante una nueva corrida. Corregir referencias de evaluación permite reevaluar sin reentrenar; cambiar lo aprendido requiere entrenar nuevamente.

## 3 Bounding boxes y revisión manual

### Para qué se usó visión clásica

Se usaron máscaras, umbralización, operaciones morfológicas y contornos para proponer regiones candidatas y sus rectángulos. Cursar Introducción a Visión por Computadora en paralelo ayudó a entender y aplicar esas estrategias.

Su función fue **asistir la anotación**, no leer automáticamente el resultado de la tirada. Un procedimiento geométrico puede seleccionar una sombra, textura, parte del fondo o una caja demasiado amplia. Tener una propuesta automática no garantiza una buena etiqueta supervisada.

### Qué es el riesgo

El riesgo es una suma de penalizaciones heurísticas usada para ordenar la revisión:

```text
R = min(100, max(0, Σ w_j I_j − 40 I_manual))
```

Cada indicador vale uno cuando se activa una condición. Los pesos son fijos. Algunas ramas usan `if/elif`, por lo que no se acumulan todos los umbrales de una misma familia. Otras señales sí se acumulan, aunque estén correlacionadas.

| Condición | Puntos |
| --- | ---: |
| Estado `low_confidence`, `auto_grabcut` o `read_error` | +26 |
| Confianza <0,60; si no, <0,85 | +22; +10 |
| Área relativa >0,65; si no, >0,42; si no, >0,32 | +30; +20; +8 |
| Área relativa <0,018; si no, <0,035 | +18; +8 |
| Relación ancho/alto <0,35 o >2,6 | +16 |
| Ocupa más de 0,78 de algún eje | +14 |
| Margen normalizado ≤0,002; si no, <0,025 | +12; +6 |
| Distancia del centro normalizado al centro de imagen >0,46 | +12 |
| No se puede leer la imagen | +50 |
| Alternativa interna con área relativa a caja actual <0,45 y score >0,42 | +24 |
| Si no se cumple la anterior, alternativa con área <0,65 y score >0,35 | +10 |
| Densidad de bordes <0,015 y contraste <0,09 | +8 |
| Procedencia manual | −40, con límite inferior cero |

Prioridad baja: R <30. Media: 30 ≤ R <50. Alta: R ≥50. El valor almacenado se limita a 100 y se redondea a tres decimales.

El score de la alternativa interna también es heurístico: combina ganancia de tamaño, ocupación del contorno y solapamiento. No es una salida del detector entrenado.

**Ejemplo didáctico:** en una imagen 480 × 480, una caja `[0,0,384,384]` ocupa 0,64 del área y 0,80 de cada eje. Con confianza 0,80 suma 20 por área, 14 por eje, 12 por borde y 10 por confianza: **56**. Se asume estado normal, imagen legible, textura suficiente, ninguna alternativa penalizada y procedencia no manual. No significa 56 % de probabilidad de error.

Se comenzó revisando los casos más sospechosos, corrigiendo o aceptando la caja. El snapshot de entrenamiento contiene **9.890 cajas de procedencia manual**. La reducción de riesgo por procedencia manual evita volver a priorizarlas del mismo modo, pero no certifica que sean correctas.

## 4 Separación y generalización

### Por qué agrupar antes de separar

Dos imágenes casi iguales a ambos lados de train y test pueden producir una estimación demasiado optimista. El modelo puede beneficiarse de memorizar condiciones muy específicas que se repiten, sin que eso demuestre generalización a escenas variadas.

Se construyeron grupos visuales con similitud perceptual, información de color y revisión manual. La unidad que se asigna a una partición es el grupo, no cada archivo de forma independiente. La garantía precisa es **sin grupos visuales construidos compartidos entre particiones**. No equivale a demostrar ausencia absoluta de toda similitud residual.

| Fuente | Train | Validación | Test |
| --- | ---: | ---: | ---: |
| Kaggle | 16.119 | 87 | 1 |
| Propias | 6.398 | 2.798 | 2.874 |
| Total | 22.517 | 2.885 | 2.875 |

Validación y test están compuestos principalmente por fotos propias porque tienen mayor variedad de fondos y ángulos. Las distribuciones de las fuentes no son idénticas; el rendimiento obtenido describe estas particiones, no cualquier entorno imaginable.

### Qué hace cada conjunto

- **Train:** contribuye a la pérdida y a las actualizaciones de pesos.
- **Validación:** permite seleccionar hiperparámetros, checkpoint y momento de parada. No actualiza pesos mediante backpropagation, pero sí influye en decisiones del procedimiento.
- **Test:** evalúa el modelo elegido. No debe convertirse en otra validación mediante ajustes reiterados guiados por sus resultados.

Si se diseñan mejoras a partir de errores de test, es válido investigarlas, pero para estimar imparcialmente su rendimiento conviene una nueva evaluación reservada. El conjunto observado ya influyó en las decisiones futuras.

## 5 Desbalance y augmentación

### El desbalance real

En train hay 2.232 imágenes d4 y 6.087 d20. Entre clases combinadas también hay diferencias fuertes: d6_1 tiene 1.064 ejemplos y d20_19 tiene 95. Balancear tipos y balancear las 60 clases no es el mismo problema.

Estratificar ayuda a conservar representación en las particiones. Usar macro F1 evita que el promedio quede dominado únicamente por clases frecuentes. **Ninguna de esas dos cosas repondera la pérdida de entrenamiento.** La entropía cruzada final no lleva pesos por clase.

Opciones futuras: más datos de las clases difíciles, muestreo balanceado, CE ponderada o pérdidas adaptadas al desbalance. Deben compararse con el mismo protocolo. Repetir pocas imágenes mediante sobremuestreo puede aumentar sobreajuste. El desbalance entre celdas positivas y negativas de objectness es otro problema distinto al desbalance entre tipos de dado.

### Pipeline de aumentación

Solo train recibe transformaciones aleatorias. Validación y test usan preparación determinística.

1. Con probabilidad 0,35 se entra a la rama de compositing. Se extrae una región del dado, se estima una máscara y se compone sobre otro fondo.
2. Dentro de esa rama, DTD se intenta con probabilidad 0,90 cuando las texturas están disponibles. El resto utiliza fondos procedurales o rutas de respaldo.
3. Si Albumentations está disponible, se aplican transformaciones afines, perspectiva y cambios fotométricos según sus probabilidades.
4. Después también pueden aplicarse las transformaciones propias de brillo/contraste, desenfoque y traslación. **No son necesariamente una alternativa excluyente a Albumentations.**

La probabilidad nominal conjunta de entrar a compositing e intentar DTD es `0,35 × 0,90 = 0,315`. No se debe decir que 90 % de todas las imágenes tienen fondo DTD. La disponibilidad o lectura de texturas puede modificar la frecuencia efectiva.

La máscara no es una segmentación perfecta. Puede arrastrar fondo o producir bordes artificiales. También una transformación intensa puede borrar el número y dejar de preservar la etiqueta. Hay que controlar la semántica, además de transformar correctamente las coordenadas de la bbox.

### Por qué es regularización

La augmentación expone al modelo a variaciones que queremos que tolere y reduce su dependencia de detalles accidentales del conjunto. No crea nuevas observaciones independientes del mundo real. Tampoco garantiza que aprenda las invariancias deseadas ni que mejore cualquier métrica.

En este proyecto su motivación es razonable, pero no hubo una comparación controlada que aislara el aporte de cada transformación. Los rangos y probabilidades son decisiones heurísticas.

## 6 Arquitectura completa

El modelo implementa la idea de predecir cajas y categorías con una única red sobre la imagen completa, característica central de [YOLO](https://arxiv.org/abs/1506.02640). Es **YOLO-like propio**, no una reproducción exacta de una versión comercial ni un modelo de Ultralytics con pesos preentrenados.

El recorrido es: entrada, backbone residual, fusión multiescala, tres heads, decodificación y selección global. Tiene **10.186.595 parámetros**.

### Backbone y dimensiones

En esta tabla las formas están escritas como alto × ancho × canales. En los tensores internos de PyTorch, los canales van antes de las dimensiones espaciales.

| Paso | Operación principal | Salida |
| --- | --- | --- |
| Entrada | RGB | 320 × 320 × 3 |
| Stem, primera convolución | 3×3, stride 1, 32 canales | 320 × 320 × 32 |
| Stem, segunda convolución | 3×3, stride 2, 32 canales | 160 × 160 × 32 |
| Etapa 2 | Stride 2 y 1 bloque residual | 80 × 80 × 64 |
| Etapa 3, p3 | Stride 2 y 2 bloques residuales | 40 × 40 × 128 |
| Etapa 4, p4 | Stride 2 y 2 bloques residuales | 20 × 20 × 256 |
| Etapa 5, p5 | Stride 2 y 1 bloque residual | 10 × 10 × 512 |

El bloque básico `ConvBNAct` contiene convolución sin bias, BatchNorm y SiLU. BatchNorm ya aporta un desplazamiento aprendido. Los heads tienen una convolución final 1×1 para generar sus salidas.

Aunque el código llama `CSPStage` a las etapas, estas encadenan una convolución y bloques residuales. **No implementan la división y reunión de ramas propia de CSP.** En la defensa corresponde describir un backbone residual.

### Qué hace un residual

```text
F(x) = ConvBNAct 3×3 de C/2 a C
       aplicada después de ConvBNAct 1×1 de C a C/2

y = x + F(x)
```

Las dimensiones de x y F(x) coinciden para poder sumarlas. El bloque aprende una modificación de la representación de entrada. La conexión identidad ofrece una ruta adicional de propagación para activaciones y gradientes, motivación del [aprendizaje residual](https://arxiv.org/abs/1512.03385). No significa que el gradiente jamás se reduzca ni que cualquier profundidad vaya a funcionar bien.

### FPN y PAN del proyecto

Una capa profunda tiene menos resolución espacial y un campo receptivo teórico mayor. Las capas menos profundas conservan más detalle de posición. La fusión combina representaciones de ambos niveles.

La idea de combinar niveles mediante un recorrido desde características profundas y conexiones laterales se relaciona con [FPN](https://arxiv.org/abs/1612.03144). El camino adicional de agregación hacia resoluciones menores se inspira en [PANet](https://arxiv.org/abs/1803.01534). El código del proyecto es una adaptación y usa concatenación, no una copia literal de todas las operaciones de esos trabajos.

```text
n5 = lateral_1x1(p5)                              10×10×256
n4 = Conv3x3(concat(up(n5), lateral_1x1(p4)))       20×20×256
n3 = Conv3x3(concat(up(n4), lateral_1x1(p3)))       40×40×128

p4_out = Conv3x3(concat(down(n3), n4))             20×20×256
p5_out = Conv3x3(concat(down(p4_out), n5))          10×10×256

Heads sobre n3, p4_out y p5_out
```

`up` usa interpolación nearest. `down` usa una convolución con stride 2. `concat` une canales: no suma elemento a elemento. La convolución posterior aprende cómo mezclar la información concatenada.

Tres escalas significa **tres resoluciones internas**, no tres imágenes de entrada ni tres modelos. Tampoco hay asignación exclusiva de un tamaño de dado a cada head: los tres reciben supervisión del mismo objeto.

### Los heads

Cada head aplica ConvBNAct 3×3 y una convolución 1×1. Por celda produce:

```text
65 salidas = 4 parámetros de caja + 1 logit de objectness + 60 logits de clase
```

Las salidas tienen formas `B×40×40×65`, `B×20×20×65` y `B×10×10×65`. Por imagen se generan `1.600 + 400 + 100 = 2.100` candidatas.

Objectness tiene un objetivo binario por celda. La clase es una elección entre 60 categorías mutuamente excluyentes. Por eso se usa sigmoide para el primero y softmax para las clases al interpretar la salida.

## 7 Decodificación e inferencia

### Cómo se convierte la salida en una caja

Para una celda de índices gx, gy en una grilla de Wg × Hg:

```text
cx = (sigmoid(tx) + gx) / Wg
cy = (sigmoid(ty) + gy) / Hg
w  = sigmoid(tw)
h  = sigmoid(th)

x1 = cx − w/2      y1 = cy − h/2
x2 = cx + w/2      y2 = cy + h/2
```

Las esquinas se limitan a [0,1]. Ancho y alto están normalizados respecto de **toda la entrada**, no del tamaño de la celda. El centro se parametriza dentro de la celda. Después se recuperan las coordenadas de la imagen original invirtiendo el letterbox.

**Ejemplo didáctico:** en una grilla de 40×40, gx = 10 y sigmoid(tx) = 0,5 dan cx = 10,5/40 = 0,2625. Si w = 0,20, el ancho equivale a 64 píxeles de una entrada de 320. No está limitado a los 8 píxeles de ancho de la celda.

### Cómo se combinan los scores

```text
clase_i = argmax softmax(logits_clase_i)
score_i = sigmoid(logit_obj_i) × max softmax(logits_clase_i)
ganadora = argmax score_i entre las 2.100 candidatas
```

Ejemplo didáctico: A tiene 0,90 de objectness y 0,40 para su clase, producto 0,36. B tiene 0,70 y 0,80, producto 0,56. Gana B aunque su objectness sea menor.

El producto es un criterio de ordenamiento. No es IoU, no está demostrado como probabilidad calibrada de acertar toda la tarea y no garantiza que la caja encierre el dado.

No se promedian cajas ni se aplica NMS: se elige una sola candidata global. NMS normalmente elimina detecciones redundantes entre múltiples propuestas de salida, conservando las de mayor score según solapamiento. No hace falta para devolver exactamente una candidata, pero esa simplificación limita el problema que se resuelve.

### Por qué puede acertar la clase con una caja equivocada

El modelo **no recorta su bbox predicha para luego clasificar ese recorte**. Caja y clase se producen desde características compartidas con un campo receptivo que puede incluir el dado y contexto. Puede seleccionar una celda cuya clase coincida pero cuya regresión geométrica sea mala.

Por eso no se debe explicar una caja incorrecta como prueba de que el clasificador “no vio el dado”. La razón para rechazar ese caso es que no cumple el objetivo conjunto de detección, no que conozcamos exactamente qué región causó la decisión de clase.

## 8 Supervisión y pérdida

### Asignación de positivos

Se toma el centro de la bbox real y se localiza la celda que lo contiene en cada grilla. Se marca una positiva en cada escala: tres por imagen. Las demás celdas tienen objetivo de objectness cero.

Caja y clase se supervisan solamente en esas positivas. Objectness se supervisa en todas las celdas. Para el batch completo, BCE promedia sobre sus celdas y CE/GIoU sobre los objetos positivos. Luego se promedian los términos entre escalas.

Esta asignación es una simplificación del problema de una instancia. No es matching multinstancia, no usa anchors y no aprende una asignación exclusiva por tamaño. Tampoco hay focal loss ni reponderación especial positivo/negativo en el término de objectness.

### Fórmula

```text
L = (1/3) Σ_escala [5 L_GIoU + L_BCE_obj + L_CE_clase]
```

El peso cinco aumenta la importancia relativa nominal del término geométrico. No implica que su gradiente sea exactamente cinco veces mayor que los otros: las magnitudes y derivadas de las pérdidas pueden ser distintas.

### Entropía cruzada de clase

Para una etiqueta correcta y y probabilidades p:

```text
CE = −log(p_y)
```

Si el modelo asigna 0,8 a la clase real, la pérdida es aproximadamente 0,223. Si asigna 0,1, es 2,303. Penaliza dar poca probabilidad a la clase correcta, incluso antes de que cambie el argmax.

La implementación recibe logits mediante `cross_entropy`; no se debe aplicar softmax antes de esa llamada. La operación integra la normalización y el logaritmo de forma numéricamente estable.

### Entropía cruzada binaria

```text
BCE = −[y log(p) + (1−y) log(1−p)]
```

Se usa para el objetivo de presencia por celda. `binary_cross_entropy_with_logits` recibe logits y realiza internamente una formulación estable de la sigmoide y la pérdida.

### IoU y GIoU

```text
IoU = área(A ∩ B) / área(A ∪ B)
GIoU = IoU − área(C fuera de A ∪ B) / área(C)
L_GIoU = 1 − GIoU
```

C es el menor rectángulo que contiene las dos cajas. IoU vale cero para cajas sin solapamiento, y esa región puede no aportar una señal útil de desplazamiento al optimizar solo IoU. GIoU agrega información geométrica del recinto común, motivación de la [pérdida GIoU](https://arxiv.org/abs/1902.09630). No prometer que siempre produce un gradiente no nulo en cualquier configuración.

**Ejemplo didáctico:** dos cajas tienen área 100 cada una e intersección 50. La unión vale 150 y la IoU es 1/3. No es 0,5: el denominador es la unión, no el área de una sola caja.

## 9 Entrenamiento y elección del modelo

### Configuración final

| Elemento | Valor o criterio |
| --- | --- |
| Optimizador | AdamW |
| Learning rate inicial | 0,0005 |
| Weight decay | 0,0005 |
| Batch size | 16 |
| Scheduler | CosineAnnealingLR |
| LR mínimo configurado | 0,00001 |
| Máximo de épocas | 300 |
| Early stopping | Paciencia 15 según score de validación |
| Mejor época | 117 |
| Última época | 132 |
| Clipping | Norma global máxima 10 |
| Dropout final | 0 |
| Label smoothing final | 0 |
| Semilla configurada | 42 |

El YAML contiene `warmup_epochs: 3`, pero el entrenador no implementa ese warm-up. No presentarlo como una técnica aplicada. El coseno tiene horizonte de 300 épocas: detenerse en la 132 no significa haber llegado al mínimo de LR configurado.

### Qué sucede en un minibatch

1. Se cargan imágenes y targets y se aplica la preparación correspondiente a train.
2. `zero_grad` limpia gradientes previos, porque PyTorch los acumula por defecto.
3. El forward produce las tres salidas.
4. La pérdida compara predicciones y objetivos.
5. `backward` calcula gradientes mediante la regla de la cadena.
6. El clipping limita su norma.
7. `optimizer.step` actualiza los parámetros.

Al terminar la época se actualiza el scheduler y se evalúa en validación. Se guarda el mejor checkpoint según el score, no simplemente el último ni el de menor pérdida de train.

### Búsqueda de hiperparámetros

Se compararon **14 configuraciones** con 25 % estratificado de train, validación completa, hasta 20 épocas y fondos simples. Se probaron LR, weight decay, dropout, label smoothing y peso de bbox. La tabla completa está en `runs/experimentos/hparam_grid_reviewed/grid_summary.csv` y en el respaldo de la presentación.

La configuración con LR y WD de 5e−4, dropout y smoothing cero, y peso de caja cinco obtuvo el mejor score observado en ese protocolo reducido. Luego se entrenó con todo train y fondos DTD.

No fue una búsqueda exhaustiva de toda arquitectura posible. Una corrida por configuración no mide variabilidad entre semillas. Como el protocolo final cambia datos y fondos, no se puede atribuir toda mejora final a un solo hiperparámetro.

### Score de selección

```text
S = 0,4 map50_95_proxy
  + 0,4 F1_macro_clase_con_rechazo_IoU50
  + 0,2 F1_macro_tipo_con_rechazo_IoU50
```

Combina localización y clasificación con rechazo geométrico. Los coeficientes son heurísticos. El tipo recibe menos peso porque ya forma parte de la clase conjunta; esto explica la intención, no demuestra optimalidad de los coeficientes.

No confundir **riesgo de anotación**, **score de candidata** y **score de validación**. Ordenan cajas para revisar, candidatos de una imagen y checkpoints, respectivamente.

## 10 Métricas y resultados

### Tres preguntas diferentes

1. **Clasificación sin IoU:** ¿coincide la etiqueta, sin considerar dónde quedó la caja?
2. **Acierto estricto:** ¿coincide la etiqueta y además IoU ≥0,50?
3. **F1 de detección:** ¿cuántos verdaderos positivos, falsos positivos y falsos negativos produce el sistema cuando se exige etiqueta y localización?

También se puede descomponer la etiqueta en tipo y valor. Acertar el valor numérico aislado no garantiza acertar el tipo: predecir d8_3 para d20_3 coincide en valor, pero falla en clase conjunta.

### Precision, recall y F1

```text
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 TP / (2 TP + FP + FN)
```

Precision pregunta qué fracción de las predicciones contabilizadas para una clase es correcta. Recall pregunta qué fracción de los objetos reales de esa clase se recupera. F1 combina ambas mediante media armónica.

- **Macro:** calcula por clase y promedia con igual peso. Hace visibles dificultades de clases pequeñas, aunque sus estimaciones pueden ser más variables.
- **Weighted:** pondera los F1 por soporte real. Puede ocultar problemas de clases minoritarias.
- **Micro:** agrega TP, FP y FN antes de calcular. No es sinónimo de macro.
- **Balanced accuracy:** promedio del recall por clase; no incorpora precision como F1.

En clasificación multiclase de una etiqueta y sin rechazos, micro F1 coincide con accuracy. Esa igualdad no debe trasladarse sin revisar el protocolo a otras tareas.

### F1 con rechazo y F1 de detección

El F1 usado para selección reemplaza predicciones con IoU <0,50 por una etiqueta de rechazo excluida del promedio. Esto produce un FN para la clase real, pero no carga un FP a una de las 60 clases por la etiqueta que había emitido originalmente el modelo.

El F1 de detección sí contabiliza una predicción no emparejada como FP de la clase predicha y el objeto no recuperado como FN de la clase real. Un TP exige etiqueta correcta y suficiente solapamiento.

**Ejemplo didáctico:** diez imágenes de una sola clase, todas las etiquetas coinciden, pero dos cajas están mal ubicadas.

| Criterio | TP | FP | FN | F1 |
| --- | ---: | ---: | ---: | ---: |
| Clasificación sin IoU | 10 | 0 | 0 | 1,000 |
| Clasificación con rechazo | 8 | 0 | 2 | 0,889 |
| Detección | 8 | 2 | 2 | 0,800 |

Esto explica por qué los nombres completos de las métricas importan.

### Los proxies geométricos

`ap50_proxy` es la fracción de imágenes cuya bbox supera IoU ≥0,50. `map50_95_proxy` promedia esa fracción para umbrales 0,50, 0,55, …, 0,95. Son medidas de localización y no exigen clase correcta.

No son AP/mAP COCO: no integran curvas precision-recall ordenadas por confianza con el protocolo de detección correspondiente. El prefijo `proxy` debe conservarse.

### Resultados de test que hay que conocer

| Medida | Resultado |
| --- | ---: |
| Imágenes de test | 2.875 |
| Acierto completo, clase e IoU ≥0,50 | 43,83 % |
| Tipo correcto e IoU ≥0,50 | 66,54 % |
| Resultado numérico correcto e IoU ≥0,50 | 45,04 % |
| Clase correcta sin IoU | 61,01 % |
| Tipo correcto sin IoU | 90,16 % |
| Resultado numérico correcto sin IoU | 62,85 % |
| IoU media | 0,646 |
| IoU mediana | 0,721 |
| Fracción con IoU ≥0,50 | 72,83 % |
| map50_95_proxy | 0,438 |
| F1 macro de clase con rechazo | 0,460 |
| F1 macro de detección de clase | 0,399 |
| F1 macro de detección de tipo | 0,634 |
| Casos de IoU cero | 86, aproximadamente 2,99 % |

La conclusión defendible es que reconocer el tipo es considerablemente más fácil que resolver simultáneamente clase completa y caja. No hay que presentar el 90,16 % como rendimiento integral del detector.

### Taxonomía y d4

| Categoría respecto de la referencia | Imágenes |
| --- | ---: |
| Clase y localización correctas | 1.260 |
| Solo error de clase | 834 |
| Solo error de localización | 494 |
| Ambos errores | 287 |

El d4 alcanzó 9 % de acierto completo en sus 100 imágenes de test. Es el tipo menos representado en el conjunto total y presenta dificultad de lectura: algunos diseños muestran el valor cerca del vértice y otros en la base. Algunas perspectivas también se confunden con d8. Son explicaciones plausibles, no causas aisladas experimentalmente.

### Matrices de confusión

Las matrices de clasificación de test comparan etiquetas **sin condicionar por IoU**. Filas: referencia. Columnas: predicción. Normalizar por fila muestra proporciones dentro de cada clase real, pero oculta el soporte si no se informa aparte.

La matriz de seis tipos resume confusiones de forma. La de 60 clases permite estudiar tipo y resultado juntos. Una diagonal alta en una matriz sin IoU no prueba buena localización.

### Advertencia sobre nombres históricos

En los historiales de entrenamiento, `class_accuracy` ya exige IoU y `class_macro_f1` es el F1 con rechazo. En los archivos de `evaluate_split`, las claves sin sufijo describen clasificación sin IoU, y las variantes estrictas o con rechazo llevan sufijos. **No comparar solo por el nombre de una columna: revisar su definición y archivo de origen.**

## 11 Curvas y análisis de errores

Una pérdida de train decreciente indica mejor ajuste al objetivo usado para entrenar. No garantiza mejores resultados fuera de train. La pérdida y el score de validación son cantidades distintas y no tienen por qué seguir la misma trayectoria.

La época 117 obtuvo el mejor score. El entrenamiento continuó hasta la 132 sin superarlo. Early stopping usa esa ausencia de mejora para parar; el checkpoint seleccionado sigue siendo el de 117.

Una meseta puede estar relacionada con capacidad, optimización, ruido de etiquetas, datos poco diversos o diferencias entre particiones. La forma de una curva no identifica por sí sola una causa única.

### Qué permite concluir IoU cero

IoU cero solo dice que referencia y predicción no se superponen. En la auditoría visual aparecen casos donde la referencia está en el fondo y la predicción encierra el dado, y otros donde la predicción selecciona fondo.

Que la caja predicha encierre el dado no demuestra además que su tipo y valor sean correctos. Hay que inspeccionarlos por separado. La auditoría fue parcial: no estimó qué proporción de los 86 casos corresponde a cada causa, ni autoriza a borrar automáticamente todos esos casos de la evaluación.

Un protocolo posterior razonable sería definir criterios de anotación, revisar de manera consistente, guardar versiones y recalcular métricas sobre las referencias corregidas. Si se corrigen etiquetas de train, una nueva corrida permite medir el efecto en el aprendizaje.

## 12 Uso local y límites del producto

`predict_video.py` acepta un archivo de video o un índice de cámara. Carga el checkpoint, prepara cada imagen, obtiene una candidata, recupera coordenadas originales y dibuja caja, clase y score. No implementa aprendizaje temporal, tracking ni consenso entre observaciones sucesivas.

Desde la raíz del repositorio y con el entorno del proyecto activado:

```powershell
python -m dice_detector.predict_video --checkpoint runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/best.pt --source data/MVI_0920.MOV --display
```

Para cámara local, reemplazar `--source data/MVI_0920.MOV` por `--source 0`. `--output` permite indicar una ruta para guardar un video anotado. **Es importante especificar el checkpoint final:** el valor por defecto del script apunta a otra carpeta histórica.

La demo muestra que el modelo puede utilizarse fuera del notebook. No es una evaluación cuantitativa nueva de video ni demuestra comportamiento robusto en escenas vacías o con múltiples dados. La publicación web queda como ampliación futura.

## 13 Fundamentos de aprendizaje profundo

### Aprendizaje supervisado y riesgo empírico

Se dispone de ejemplos x e información objetivo y. Una función parametrizada fθ produce una predicción y se ajusta θ para reducir una pérdida promedio sobre train. Ese promedio es una aproximación al rendimiento esperado sobre la distribución de interés.

En el proyecto, y incluye geometría y categoría. Etiquetas incorrectas cambian la señal de aprendizaje: la red puede aprender a acercarse a una caja equivocada. Tener más datos con ruido sistemático no necesariamente resuelve el problema.

**Parámetros** son pesos y sesgos aprendidos. **Hiperparámetros** son decisiones como LR, número de canales, batch size o weight decay. Un tensor de activaciones es una representación calculada para una entrada, no un parámetro aprendido persistente.

### Neurona, profundidad y no linealidad

Una capa lineal realiza una transformación afín. Componer solo transformaciones lineales o afines sigue dando una transformación de esa familia. Las activaciones no lineales permiten representar relaciones más complejas.

ReLU es `max(0,x)`. Sigmoide lleva un escalar a (0,1), pero puede saturarse. Tanh lleva a (−1,1). SiLU es `x · sigmoid(x)` y es la activación usada en el modelo. Elegir SiLU tiene una motivación arquitectónica, pero no se comparó su superioridad frente a ReLU en este trabajo.

**Logit** es un valor sin normalizar. Softmax convierte un vector z en `p_i = exp(z_i) / Σ exp(z_j)`. Sus componentes suman uno, pero eso no prueba calibración ni permite reconocer automáticamente ejemplos fuera de las clases conocidas.

### Backpropagation

La red se representa como una composición de operaciones. Backpropagation aplica la regla de la cadena para calcular cómo cambia la pérdida cuando cambia cada parámetro. **Calcula gradientes; no elige por sí mismo cómo actualizar los pesos.** Eso lo hace el optimizador.

El gradiente indica una dirección local de mayor aumento. El descenso utiliza la dirección contraria, con un tamaño de paso controlado por el learning rate y, en optimizadores adaptativos, por otras estadísticas.

La función objetivo de una red profunda es no convexa. No se garantiza encontrar el mínimo global. Además, el mínimo de pérdida de train no tiene por qué corresponder al mejor modelo en generalización.

### SGD, momentum, Adam y AdamW

SGD estima el gradiente usando minibatches. El ruido de esa estimación depende, entre otras cosas, del tamaño de batch y del muestreo. Momentum acumula una dirección suavizada de actualizaciones. Adam utiliza estimaciones del primer y segundo momento de los gradientes para adaptar la actualización por parámetro.

AdamW separa el decaimiento de pesos de la actualización adaptativa. En optimizadores como Adam, añadir una penalización L2 al objetivo no es en general equivalente a ese decaimiento desacoplado, distinción desarrollada en [AdamW](https://arxiv.org/abs/1711.05101).

Un LR muy alto puede volver inestable el entrenamiento. Uno demasiado bajo puede hacer lento el progreso o dificultar llegar a una buena solución en el presupuesto disponible. No se puede diagnosticar siempre un LR incorrecto mirando un único punto de la curva.

### Epoch, batch e iteración

Un batch es un grupo de ejemplos procesados en un paso. Una iteración de optimización realiza una actualización. Una época recorre el conjunto de entrenamiento según el DataLoader. Con aumentación aleatoria, recorrer nuevamente el mismo índice no necesariamente produce los mismos píxeles.

El batch 16 es una elección práctica de costo y memoria. No se demostró que sea óptimo. Un batch mayor no garantiza mejor generalización y puede exigir adaptar la estrategia de optimización.

### Gradientes pequeños y grandes

El encadenamiento de derivadas puede atenuar o amplificar gradientes. Saturaciones, profundidad y escalas de activación influyen. Conexiones residuales, inicialización adecuada y normalización pueden facilitar la optimización.

El clipping limita la norma del gradiente antes de actualizar. En el proyecto se limita a 10. Es principalmente una herramienta de estabilidad, no una garantía contra sobreajuste ni una sustitución de elegir bien el LR.

### Convoluciones

Una convolución aprende filtros locales compartidos entre posiciones. Eso introduce un sesgo inductivo adecuado para datos con estructura espacial: los mismos patrones pueden aparecer en regiones distintas. La profundidad permite combinar patrones locales en representaciones más complejas.

El número de parámetros de una convolución estándar sin bias es `kH × kW × Cin × Cout`. No depende directamente del alto y ancho de la imagen, aunque el costo de cálculo y memoria de activaciones sí crece con ellos.

Para una dimensión espacial:

```text
salida = floor((entrada + 2 padding − dilatación (kernel−1) − 1) / stride + 1)
```

Stride 2 reduce resolución. Padding controla bordes y tamaño de salida. Una convolución 1×1 mezcla canales por posición, pero no amplía por sí sola el campo receptivo espacial. Aumentar canales permite más características, sin que cada canal tenga necesariamente una interpretación humana simple.

### Campo receptivo e invariancia

El campo receptivo teórico es la región de entrada que puede influir en una activación. No implica que todos esos píxeles tengan igual influencia efectiva. Las capas profundas suelen combinar información de regiones mayores.

Equivariancia significa que una transformación de la entrada produce una transformación correspondiente en la salida. Invariancia significa que la salida no cambia. Para detección queremos que mover el dado mueva la caja, no que la caja permanezca fija. La categoría debería conservarse si la transformación no cambia el resultado legible.

Las convoluciones no garantizan invariancia a rotación o escala. Padding y submuestreo también limitan la equivariancia exacta a traslaciones.

### BatchNorm

En entrenamiento normaliza activaciones por canal usando estadísticas del minibatch y posiciones espaciales, y aprende escala y desplazamiento. Mantiene estadísticas acumuladas que se utilizan durante evaluación.

Ayuda a controlar escalas y puede facilitar la optimización; su efecto puede incluir regularización. No elimina la necesidad de revisar sobreajuste. Con batches pequeños o distribuciones cambiantes, las estadísticas pueden resultar poco representativas.

`model.eval()` cambia el comportamiento de módulos como BatchNorm y dropout. `no_grad()` desactiva el registro de gradientes para esas operaciones. **No son equivalentes ni se sustituyen.** Usar `eval()` tampoco cambia las clases aprendidas ni vuelve correcto un modelo.

### Sobreajuste, subajuste y capacidad

Sobreajuste es aprender particularidades de train que no generalizan adecuadamente. Subajuste es no lograr representar o ajustar suficientemente la tarea, por capacidad, entrenamiento u otras restricciones.

La diferencia entre train y valid puede orientar el diagnóstico, pero las métricas deben ser comparables y las distribuciones importan. Más parámetros no implican automáticamente mejor o peor rendimiento. Tampoco una pérdida alta demuestra por sí sola falta de capacidad: puede haber mala optimización o etiquetas ruidosas.

### Regularización

| Técnica | Qué hace | Situación en el modelo final |
| --- | --- | --- |
| Weight decay | Desalienta el crecimiento de pesos mediante decaimiento | Activo en AdamW |
| Augmentación | Introduce variaciones de entrenamiento | Activa |
| Early stopping | Limita entrenamiento según validación | Activo |
| BatchNorm | Normaliza y aprende escala/desplazamiento, con posible efecto regularizador | Activa |
| Dropout | Anula aleatoriamente activaciones durante entrenamiento | Probado en búsqueda, final en cero |
| Label smoothing | Suaviza la distribución objetivo de clase | Probado en búsqueda, final en cero |
| Clipping | Limita magnitud de gradientes | Activo como estabilidad |

La regularización suele intercambiar capacidad de ajuste de train por una expectativa de mejor generalización. Debe validarse. “Más regularización” no siempre es mejor.

### Inicialización y simetría

Los pesos necesitan una inicialización que permita romper simetrías entre unidades y mantener escalas de activaciones y gradientes razonables. Si todas las unidades equivalentes empezaran con los mismos pesos y recibieran los mismos gradientes, podrían aprender funciones redundantes.

El proyecto utiliza la inicialización de los módulos de PyTorch, sin cargar pesos preentrenados. No atribuirle una estrategia personalizada de inicialización que no figure en el código.

### Calibración y confianza

Un modelo calibrado tendría frecuencias de acierto acordes con sus probabilidades declaradas bajo un protocolo definido. Softmax y sigmoide no garantizan eso. Un score alto puede acompañar una predicción incorrecta.

Podrían estudiarse curvas de calibración y métodos de ajuste con validación. Un umbral de rechazo también requeriría definir ejemplos negativos, el costo de rechazar y una evaluación apropiada. No basta elegir un número porque parece alto.

## 14 Cómo diseñar una mejora defendible

Una mejora necesita hipótesis, comparación y criterio de éxito. Por ejemplo: “reponderar clases podría mejorar el recall del d4 sin deteriorar excesivamente el resto”. Se define qué se cambia, qué se mantiene, qué métricas se observarán y cómo se evita adaptar decisiones al test.

Una **ablación** elimina o modifica un componente manteniendo lo demás controlado para estudiar su contribución. Comparar dos corridas que cambian a la vez LR, cantidad de datos y fondos no aísla ninguna de esas causas.

Conviene repetir con varias semillas y reportar dispersión. Para intervalos sobre un conjunto con imágenes correlacionadas, remuestrear grupos puede ser más apropiado que tratar cada archivo como independiente. No se calcularon esos intervalos en los resultados finales presentados.

### Prioridades razonables para continuar

1. Definir criterios de etiquetas, ampliar auditoría y versionar los manifiestos.
2. Reentrenar con datos corregidos para medir su efecto, usando el mismo protocolo base.
3. Comparar estrategias para clases difíciles y desbalance.
4. Evaluar transferencia de aprendizaje y alternativas de arquitectura bajo condiciones comparables.
5. Incorporar escenas vacías y múltiples instancias si se amplía el alcance.
6. Mejorar la interfaz o publicar una demo web sin confundir facilidad de uso con calidad del modelo.

La reproducibilidad actual es parcial. Se fijan semillas de Python, NumPy y PyTorch, pero no todos los generadores y operaciones quedan cubiertos, y falta reconstruir completamente el entorno histórico. En particular, la configuración de compresión JPEG tiene diferencias de API: en el entorno auditado con Albumentations 2.0.8 los argumentos antiguos se ignoraban y quedaba el rango por defecto 99–100, frente a 55–95 declarado. No atribuir retrospectivamente una versión a toda la corrida sin registro.

Guardar checkpoint, configuración, versiones, semillas, snapshot de datos y definiciones de métricas permite distinguir reproducir inferencia de repetir exactamente todo el entrenamiento.

## 15 Otros temas de la materia para ubicar el proyecto

Estos conceptos amplían el repaso, pero **no son componentes del detector final**.

### Transferencia de aprendizaje

Consiste en reutilizar representaciones aprendidas en otra tarea o dataset. Se puede congelar un extractor y entrenar una cabeza, o ajustar parte o toda la red con fine-tuning. Puede reducir necesidades de datos y entrenamiento, pero depende de la compatibilidad de dominios y no garantiza mejora.

Una comparación con pesos preentrenados sería una línea futura. No decir que el proyecto hizo fine-tuning: el detector final se entrenó desde cero.

### Clasificación, detección y segmentación

Clasificación asigna categorías. Detección agrega localización por objetos. Segmentación semántica asigna una clase a cada píxel; segmentación de instancias distingue objetos individuales de una misma clase. El proyecto predice rectángulos, no máscaras por píxel como salida final.

### RNN, LSTM y GRU

Modelan secuencias mediante un estado que se actualiza a lo largo de pasos. LSTM y GRU incorporan compuertas para controlar el flujo de información. Si se entrenaran con video, podrían estudiar relaciones temporales, pero el script actual aplica un detector de imágenes y no tiene memoria temporal aprendida.

### Atención y Transformers

La atención calcula combinaciones de representaciones según compatibilidades entre consultas y claves. En atención escalada se usa `softmax(QKᵀ/√d) V`. Los Transformers combinan atención con otras operaciones y necesitan representar el orden o la posición de alguna manera según la arquitectura.

En visión se pueden usar parches como tokens. Es otra familia de representaciones, no algo presente en el backbone convolucional del proyecto. No se puede afirmar superioridad de una familia sin considerar datos, preentrenamiento, costo y protocolo.

### Autoencoders y modelos generativos

Un autoencoder aprende una representación y reconstrucción. Un VAE incorpora variables latentes probabilísticas y una regularización de su distribución. Una GAN entrena generador y discriminador con objetivos adversariales. Los modelos de difusión aprenden un proceso de eliminación de ruido bajo una formulación probabilística.

El compositing del proyecto es una transformación programada de imágenes, **no entrenamiento de un modelo generativo**. Tampoco se entrenó una red autosupervisada. Reconocer estas diferencias evita atribuir técnicas no utilizadas.

## 16 Preguntas probables y respuestas

### Por qué elegiste una CNN

Porque las imágenes tienen estructura espacial y patrones locales que se repiten. Las convoluciones comparten filtros entre posiciones. Eso ofrece una base razonable para representar bordes, formas y números. No se comparó experimentalmente contra Transformers.

### Por qué tres escalas

Para combinar detalle espacial y contexto de distintos niveles. En mi implementación todas reciben supervisión del mismo dado. No demostré una ventaja medida frente a una sola escala ni especialización automática por tamaño.

### Por qué 320 y no 640

Como compromiso práctico entre detalle y costo de entrenamiento. Aumentar resolución puede preservar números pequeños, pero consume más memoria y cálculo. No hice una búsqueda de resoluciones que probara un óptimo.

### Qué significa 65 en la salida

Cuatro parámetros geométricos, uno de objectness y 60 logits de clase por celda. No son 65 clases ni 65 cajas.

### Qué aprendió la red y qué programaste vos

Aprendió los parámetros de convoluciones y normalizaciones. Yo definí arquitectura, parametrización de cajas, asignación de positivos, pérdidas, preparación de datos y criterios de selección. El riesgo de anotación es programado, no aprendido.

### Por qué la bbox no se usa para recortar antes de clasificar

Porque caja y clase salen de heads sobre características compartidas. No hay una segunda red que reciba únicamente el recorte predicho. Esa es una alternativa de diseño, no el detector final.

### Por qué no contás el resultado cuando la caja está mal

Porque el objetivo completo exige identificar y localizar el dado. Una coincidencia de etiqueta sin ubicación correcta sirve para un diagnóstico de clasificación, pero no es un acierto de detección.

### El 90 por ciento significa que funciona bien

Ese número corresponde solo al tipo y sin condicionar por IoU. La tarea completa alcanza 43,83 %. Presentar ambas permite explicar qué parte del problema está más resuelta y cuál sigue siendo difícil.

### El d4 falla porque hay pocas fotos

Tiene menos ejemplos y lectura visual particular, y eso es una hipótesis plausible. No aislé esas causas. Para afirmarlo causalmente habría que controlar los demás factores y comparar más datos o una estrategia específica.

### Solucionaste el desbalance con macro F1

No. Macro F1 cambia cómo evalúo. La pérdida final no lleva pesos de clase. El desbalance sigue como punto de mejora para otro entrenamiento.

### Las cajas manuales son el ground truth perfecto

Son referencias de supervisión, pero pueden tener errores. La auditoría mostró casos discutibles. Por eso las métricas se interpretan respecto de esas referencias y se conserva la limitación.

### Por qué no usaste dropout en el final

Lo probé en la búsqueda y la mejor configuración observada del protocolo reducido lo dejó en cero. No concluyo que sea inútil en general. El final sí usa otras herramientas, como aumentación, weight decay y early stopping.

### Por qué AdamW

Adapta actualizaciones usando estadísticas de los gradientes y separa el decaimiento de pesos. Es una elección fundamentada de optimización y regularización. No hice una comparación completa que demuestre superioridad sobre todos los optimizadores.

### Qué selecciona el mejor checkpoint

El score combinado de localización y F1 macro con rechazo por IoU en validación. No el score de una candidata y no el F1 de detección reportado adicionalmente al final.

### Por qué tus proxies no son mAP estándar

Porque promedian fracciones de cajas que superan umbrales de IoU. No integran precision-recall ordenada por confianza y no exigen clase correcta. Sirven para mi diagnóstico de localización, con su nombre y alcance explícitos.

### Qué pasa si no hay dado

El modelo sigue emitiendo su candidata de mayor score. Para resolverlo habría que incorporar y evaluar rechazo de escenas negativas, no asumir que el argmax sabe abstenerse.

### Qué pasa si hay varios dados

Solo devuelve uno. Ampliar la tarea requiere datos y anotaciones multinstancia, cambiar asignación y pérdidas según el diseño, conservar varias detecciones y definir evaluación y posprocesamiento adecuados.

### Hace falta reentrenar para cambiar una métrica

No, si solo cambio el cálculo sobre predicciones del mismo checkpoint. Sí debo distinguir el nuevo reporte del criterio histórico de selección. Cambiar la pérdida, los pesos del modelo o el aprendizaje a partir de etiquetas corregidas requiere entrenamiento.

### Por qué no alcanza con fijar la semilla

Porque hay varios generadores aleatorios, operaciones y dependencias. Además necesito versiones y datos idénticos. La semilla es una parte del control experimental, no una garantía universal.

### Publicarlo en una web mejora el modelo

Mejora la accesibilidad, no sus métricas por sí mismo. Son tareas distintas: servir inferencia y mejorar el aprendizaje. El prototipo actual funciona localmente sobre imágenes, video o cámara.

## 17 Autoevaluación sin mirar respuestas

1. Dibujá el recorrido de una imagen y anotá las formas del stem y las cuatro etapas.
2. Explicá la diferencia entre suma residual y concatenación.
3. Calculá de dónde salen las 2.100 candidatas y los 65 valores por celda.
4. Decodificá un centro de caja en una grilla de 20×20 con un índice y una sigmoide elegidos por vos.
5. Describí qué celdas reciben cada término de la pérdida.
6. Explicá por qué no usás accuracy como pérdida diferenciable de entrenamiento.
7. Reconstruí el ejemplo de F1 1,000 / 0,889 / 0,800.
8. Explicá por qué dividir RGB por 255 y BatchNorm no son la misma operación.
9. Separá tres causas posibles de un mal resultado: dato, optimización y arquitectura. Proponé una comparación para cada una.
10. Justificá las tres particiones sin decir que validación nunca influye en el modelo.
11. Explicá por qué test observado repetidamente puede perder su función de evaluación reservada.
12. Contá qué cambiarías para detectar dos dados y para rechazar una escena vacía.
13. Enumerá las técnicas activas y desactivadas de regularización del final.
14. Diferenciá una afirmación medida, una hipótesis causal y una elección heurística del proyecto.
15. Resumí el resultado principal en una oración sin usar el 90,16 % como rendimiento integral.

Para la pregunta 6: accuracy depende de decisiones discretas como argmax y no aporta una señal de gradiente útil para este entrenamiento. CE sí distingue cuánto apoyo recibe la clase correcta y permite optimizar mediante gradientes.

## 18 Dónde comprobar cada parte

Las rutas siguientes son relativas a la raíz del repositorio.

| Tema | Archivo o carpeta |
| --- | --- |
| Informe vigente | `docs/Informe_Final_Detector_Dados.docx` |
| Guion de exposición | `docs/guion_defensa_final.md` |
| Arquitectura y decodificación | `src/dice_detector/models/yolo_like.py` |
| Pérdida y positivos | `src/dice_detector/losses.py` |
| Lectura y preparación de ejemplos | `src/dice_detector/dataset.py` |
| Letterbox y compositing | `src/dice_detector/augmentation.py` |
| Riesgo de anotaciones | `src/dice_detector/score_bbox_quality.py` |
| Generación de cajas | `src/dice_detector/annotations.py`, `generate_bboxes.py` |
| Grupos y partición | `src/dice_detector/build_visual_batches.py`, `prepare_visual_split.py` |
| Sincronización | `src/dice_detector/synchronize_annotations.py` |
| Verificación de datos | `src/dice_detector/validate_dataset.py` |
| Loop de entrenamiento | `src/dice_detector/train_detector.py` |
| Configuración final | `configs/experimentos/final_reviewed_dtd_best_hparams.yaml` |
| Grid search | `runs/experimentos/hparam_grid_reviewed/grid_summary.csv` |
| Definiciones de métricas | `src/dice_detector/metrics.py`, `evaluate_split.py` |
| Predicción y demo | `src/dice_detector/infer.py`, `predict_video.py` |
| Análisis de resultados | `notebooks/analisis_resultados_modelo.ipynb` |
| Figuras y errores de validación | `notebooks/figuras_informe_final.ipynb` |
| Auditoría de cajas sin solapamiento | `notebooks/auditoria_iou_cero.ipynb` |

La corrida final está en:

```text
runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/
```

Ahí se encuentran `best.pt`, `metrics_history.jsonl` y las carpetas `test_evaluation/` y `validation_evaluation/`. En test son especialmente útiles `test_summary.json`, `test_predictions.csv`, `test_metrics_by_die_type.csv` y `test_confusion_matrix_class60.png`.

La existencia de módulos para Ultralytics, clasificación de recortes o dos etapas no significa que se hayan utilizado como modelo final. El flujo defendido es el de `YoloLikeDetector` entrenado mediante `train_detector.py`.

## 19 Repaso de cinco minutos

### Los números esenciales

- 28.277 imágenes: 16.207 de Kaggle y 12.070 propias.
- Canon PowerShot SX40 HS. Kaggle aportaba tipo; resultado anotado manualmente.
- Train 22.517, validación 2.885, test 2.875. Grupos construidos no compartidos.
- Archivos 480×480, entrada de red 320×320 RGB en [0,1].
- Seis tipos, 60 clases conjuntas. Un dado principal por imagen.
- Backbone residual, fusión tipo FPN/PAN, tres heads. 10,19 millones de parámetros.
- Grillas 40×40, 20×20 y 10×10. 2.100 candidatas, 65 salidas por celda.
- Score de candidata: sigmoide de objectness por máxima probabilidad softmax.
- Tres positivos por imagen. Pérdida GIoU, BCE y CE con pesos 5, 1, 1.
- AdamW, LR 5e−4, WD 5e−4, batch 16. Dropout y smoothing cero.
- Grid de 14 configuraciones. Mejor época 117, fin 132, paciencia 15.
- Test completo: 43,83 %. Tipo sin IoU: 90,16 %. Tipo con IoU: 66,54 %.
- IoU media 0,646. F1 macro de detección de clase 0,399. IoU cero: 86 casos.

### Las distinciones que no se pueden perder

- Propuesta automática no significa anotación correcta.
- Riesgo no significa probabilidad de error.
- Grupo inferido no significa video original identificado.
- Macro F1 no significa entrenamiento balanceado.
- Score de candidata no significa IoU ni score de checkpoint.
- Una escala es una resolución interna, no otro modelo.
- Clasificación sin IoU no significa detección correcta.
- F1 con rechazo no es igual a F1 de detección.
- Proxy geométrico no es mAP COCO.
- Corregir manifiestos no modifica pesos ya aprendidos.
- Semilla fija no garantiza reproducibilidad completa.
- Demo de video no significa modelo temporal ni publicación web.

### Cierre para decir con tus palabras

“Construí un sistema completo: preparé y anoté datos, revisé cajas, separé grupos visuales y entrené un detector propio desde cero. El modelo reconoce el tipo con más facilidad que la tarea completa de localizar y leer el resultado. La evaluación de test muestra tanto lo conseguido como los límites, y el análisis de errores deja un procedimiento concreto para mejorar datos y entrenamiento.”
