# Guion de defensa del detector de dados

Versión de trabajo para una exposición de 30 minutos y 15 minutos de preguntas. El recorrido principal está calculado en 28 minutos; los dos restantes permiten transiciones y pausas. Las notas orales son una base para ensayar, no un texto para leer ni para copiar completo a las diapositivas. No se modifica el informe ni se generan todavía slides.

La pregunta que organiza la defensa es: ¿cómo construir los datos, entrenar desde cero y evaluar un modelo que localice un dado e interprete su resultado? El aporte comprende el dataset anotado, el procedimiento de revisión, el detector y su evaluación; no solamente una métrica final.

## Hilo de la exposición

La presentación sigue una cadena de decisiones: quería leer el resultado de un dado; para enseñárselo a una red necesitaba imágenes con tipo, resultado y caja; para confiar en la evaluación necesitaba separar imágenes relacionadas; con esos datos definí qué predice la red y cómo aprende; finalmente comprobé qué logra y dónde falla.

Los tres bloques son construir los datos, entrenar el detector y analizar sus resultados. La pregunta que queda abierta al final de cada etapa introduce la siguiente. No hace falta anunciar continuamente «ahora voy a hablar de» ni enumerar las secciones del informe.

Elegir una fotografía real con etiqueta revisada para volver a ella en las slides 2, 4, 8, 11 y 13. Sirve para conectar lo que anotamos, lo que entra en la red y lo que significa su salida. Los esquemas dibujados sobre ella deben distinguirse de las predicciones reales. Para explicar errores se utilizarán otros casos.

Las notas orales son anclas para hablar con palabras propias. Las indicaciones visuales y advertencias técnicas son para preparar y ensayar; no hay que leerlas. Explicar primero qué se hizo y por qué; mencionar las limitaciones donde cambian la interpretación y desarrollar el detalle en preguntas. Los tiempos son presupuestos para explicar los gráficos, no duraciones verificadas del texto leído.

## Recorrido y tiempos

Las justificaciones se distinguen en tres niveles: fundamento conceptual, comparación experimental dentro del proyecto y elección heurística o de alcance. Que una operación tenga fundamento no demuestra que la configuración concreta sea óptima. En las notas, «frase conceptual» se integra al relato reemplazando una descripción equivalente; «para profundizar» queda para preguntas o se usa si el ensayo deja tiempo.

| Slide | Tema | Duración | Acumulado |
| --- | --- | --- | --- |
| 1 | Leer una tirada | 0:45 | 0:45 |
| 2 | Alcance y recorrido | 1:00 | 1:45 |
| 3 | Dos fuentes de datos | 1:15 | 3:00 |
| 4 | Preparar imágenes y proponer cajas | 1:30 | 4:30 |
| 5 | Riesgo y revisión manual | 2:00 | 6:30 |
| 6 | Separación por grupos visuales | 1:30 | 8:00 |
| 7 | Desbalance y augmentación | 1:30 | 9:30 |
| 8 | Arquitectura completa | 0:45 | 10:15 |
| 9 | Backbone residual | 1:45 | 12:00 |
| 10 | Fusión de escalas | 1:45 | 13:45 |
| 11 | Salidas y selección de candidata | 2:00 | 15:45 |
| 12 | Asignación de objetivos y pérdida | 1:45 | 17:30 |
| 13 | Qué significa acertar | 1:45 | 19:15 |
| 14 | Entrenamiento y selección del modelo | 1:45 | 21:00 |
| 15 | Curvas de aprendizaje | 1:15 | 22:15 |
| 16 | Resultados finales | 1:30 | 23:45 |
| 17 | Errores por tipo y resultado | 1:30 | 25:15 |
| 18 | Qué significa IoU cero | 1:00 | 26:15 |
| 19 | Demo local | 0:45 | 27:00 |
| 20 | Conclusiones | 1:00 | 28:00 |

## Diapositiva 1 Leer una tirada

**Mensaje:** detectar el dado e interpretar el resultado son dos problemas distintos que deben resolverse juntos.

**En pantalla:** título, nombre y materia; una imagen real con un dado. Revelar después la caja y la etiqueta. No abrir con una lista de tecnologías.

**Guion oral:** «Si miramos esta foto, vemos un dado y varios números. Para registrar una tirada necesitamos decidir cuál es el resultado. Me propuse construir un modelo que haga eso a partir de una imagen: que encuentre el dado, reconozca su tipo y estime el resultado. Lo entrené desde cero. Voy a mostrar cómo preparé los datos, cómo funciona la red y qué pasó cuando la evalué con imágenes que no se usaron para seleccionar el modelo.»

**Visual:** fotografía verificada y salida real del checkpoint. Si se usa un ejemplo con error, identificarlo; no presentar una predicción como ground truth.

**Transición:** «Primero delimité qué caso iba a resolver.»

## Diapositiva 2 Alcance y recorrido

**Mensaje:** una imagen, un dado principal y una clase combinada.

**En pantalla:** `imagen → caja + d20_13`, separando tipo d20 y resultado 13. Debajo, una línea discreta con datos → entrenamiento → evaluación → demo y una miniatura de la red que se ampliará después. Tres preguntas orientan el recorrido: cómo construir supervisión, qué aprende la red y qué demuestra test.

**Guion oral:** «Para empezar, acoté el problema a un dado principal por imagen. La respuesta tiene dos partes: una caja que lo ubica y una etiqueta como d20_13, que indica tipo y resultado. Al combinar los resultados posibles de los seis tipos, quedan 60 clases. Elegí resolverlo con una única red, implementada en PyTorch y entrenada sin pesos preentrenados. Este esquema muestra el recorrido general; más adelante vamos a entrar en cada parte de la red.»

**Visual:** un ejemplo de salida y seis pequeños recortes de los tipos; no seis diagramas de red.

**Transición:** «Antes de diseñar la red necesitaba imágenes con las etiquetas adecuadas.»

**Frase conceptual:** «La clase conjunta representa directamente cada combinación válida de tipo y resultado. Simplifica la salida, aunque reparte los ejemplos entre 60 categorías. Entrenar desde cero fue parte del objetivo de estudiar el proceso completo, no una afirmación de que sea mejor que usar transferencia.»

**Para profundizar:** una única etiqueta permite derivar tipo y resultado sin producir pares incompatibles. La red comparte características entre clases, pero la codificación no impone explícitamente una jerarquía tipo→resultado. No se comparó con dos cabezas o clasificadores especializados. Una instancia principal limita la complejidad de asignación y evaluación; no demuestra capacidad multinstancia.

## Diapositiva 3 Dos fuentes de datos

**Mensaje:** agregar fotografías propias amplió las condiciones visuales del problema.

**En pantalla:** Kaggle 16.207 + fotografías propias 12.070 = 28.277. Canon PowerShot SX40 HS. Una fila de cuadros similares y otra de fotografías variadas.

**Guion oral:** «Empecé con unas 16 mil imágenes de Kaggle. En esta fila se ve una característica importante: hay imágenes casi iguales. La fuente indicaba el tipo de dado, pero el resultado lo tuve que anotar manualmente. Para incorporar otras condiciones tomé unas 12 mil fotografías con mi cámara, cambiando fondos, ángulos y posiciones. Acá se ve la diferencia entre ambas fuentes. En total reuní 28.277 imágenes.»

**Visual:** muestras reales sin cajas, con el mismo tamaño de presentación. Citar Kaggle al pie. No inferir un índice temporal original a partir de un nombre de archivo.

**Transición:** «Las etiquetas de clase estaban, pero todavía faltaban las cajas.»

## Diapositiva 4 Preparar imágenes y proponer cajas

**Mensaje:** la visión clásica asistió la anotación; no resolvía toda la tarea.

**En pantalla:** preparación a 480 × 480; entrada de red 320 × 320, RGB y valores en [0,1]. Secuencia original → máscara → contorno → caja propuesta.

**Guion oral:** «Primero unifiqué el tamaño de los archivos. Para entrenar, la imagen se lleva a 320 por 320 y los valores RGB se escalan a entre cero y uno. Cada transformación geométrica tiene que aplicarse también a la caja. Para generar las primeras cajas aproveché herramientas que estaba estudiando en Visión por Computadora: segmentación, operaciones morfológicas y contornos. En este ejemplo se ve cómo se obtiene una región y su rectángulo. Esto me ayudó a anotar; no resuelve la lectura del resultado. Y la propuesta automática a veces encierra una sombra o una parte del fondo.»

**Visual:** cuatro imágenes del mismo caso, no de casos distintos. En una nota oral, distinguir el redimensionado directo de las 57 imágenes especiales de Kaggle del letterbox utilizado para la entrada del modelo. Detalle de sincronización en respaldo.

**Transición:** «La siguiente pregunta fue cómo encontrar las propuestas equivocadas sin revisar todo en orden arbitrario.»

**Frase conceptual:** «Elegí 320 por 320 como compromiso entre el detalle del número y el costo de entrenamiento. Escalar RGB a [0,1] fija una escala de entrada uniforme; no significa estandarizar por media y desvío.»

**Para profundizar:** más resolución aumenta el costo de las activaciones convolucionales y puede preservar números pequeños; no se hizo una comparación de resoluciones que pruebe optimalidad de 320. El letterbox conserva proporciones y exige transformar las coordenadas de la caja con la misma escala y desplazamiento. No confundir ese paso con el redimensionado previo de archivos a 480×480.

## Diapositiva 5 Riesgo y revisión manual

**Mensaje:** el riesgo ordena la revisión; no estima una probabilidad de error.

**En pantalla:** una caja holgada, un desglose de cuatro penalizaciones y su corrección manual. Fórmula compacta:

`R = min(100, max(0, Σ w_j I_j − 40 I_manual))`

Los indicadores I_j valen 1 cuando se activa una condición. Algunas condiciones son mutuamente excluyentes dentro de una familia. El valor guardado se redondea a tres decimales.

**Ejemplo didáctico consistente con la geometría:** imagen 480×480 y caja [0,0,384,384]. Área relativa 0,64: +20; ocupa 0,80 de un eje: +14; toca un borde: +12; confianza 0,80: +10. Suponiendo estado normal, imagen legible, textura suficiente, sin alternativa interna que active penalización y sin procedencia manual: R = 56. Prioridad baja R < 30; media 30 ≤ R < 50; alta R ≥ 50. Con idénticas señales y procedencia manual sería 16; una corrección geométrica real puede cambiar además las otras señales.

**Guion oral:** «Cada regla activada aporta puntos. Esta caja ocupa el 64 % del área, el 80 % de un eje, toca el borde y tiene confianza intermedia: suma 56. Algunas señales están relacionadas y se acumulan. El valor no significa un 56 % de probabilidad de error: significa prioridad alta. Los pesos y cortes son heurísticos y no fueron calibrados con un conjunto de cajas correctas e incorrectas. Empecé por los casos de mayor riesgo y corregí o acepté la caja en el editor. El ranking se recalcula porque cambian sus características y las cajas de procedencia manual reciben una reducción de prioridad.»

**Dato de cierre:** 9.890 cajas de procedencia manual en el snapshot utilizado para entrenar. Una revisión manual no garantiza ausencia de errores.

**Visual:** cascada de suma +20 +14 +12 +10 = 56; arriba indicar «ejemplo didáctico». Si se muestra una foto real, usar sus valores reales o separar explícitamente la foto del ejemplo numérico. No usar el ejemplo simplificado de área >0,65 sin considerar la penalización por eje: necesariamente se activaría también.

**Transición:** «Las anotaciones no eran el único posible sesgo: también había imágenes casi repetidas.»

## Diapositiva 6 Separación por grupos visuales

**Mensaje:** las imágenes relacionadas se asignaron juntas a una partición.

**En pantalla:** tres grupos de imágenes → train 22.517, validación 2.885, test 2.875. Ningún grupo compartido.

**Guion oral:** «Volvamos a las imágenes casi iguales de Kaggle. Si una va a entrenamiento y otra a test, podría parecer que el modelo generaliza cuando está viendo algo muy parecido a lo que ya aprendió. Por eso agrupé imágenes relacionadas usando similitud visual y revisión manual. No tenía el identificador original de cada video: las secuencias se infirieron. Después asigné cada grupo completo a una partición. Entrenamiento ajusta los pesos, validación permite elegir el modelo y test se reserva para evaluarlo al final. No hay grupos construidos compartidos entre particiones. Validación y test contienen principalmente fotos propias, con más variedad de fondos y ángulos.»

**Visual:** usar el mismo color para todos los miembros de un grupo. Mostrar un split aleatorio incorrecto tachado y el split por grupos. La distribución exacta por fuente y los umbrales quedan en respaldo.

**Transición:** «Separar correctamente los datos no resolvía el desbalance ni la dependencia del fondo.»

**Fundamento:** imágenes correlacionadas a ambos lados del split pueden volver optimista la estimación de generalización. La unidad de separación es el grupo construido, no cada archivo. La proporción de fotos propias también cambia la distribución evaluada respecto de entrenamiento; no es una prueba exhaustiva de comportamiento en cualquier dominio nuevo. Mantener test fuera de selección evita adaptar el modelo a ese conjunto mediante decisiones repetidas.

## Diapositiva 7 Desbalance y augmentación

**Mensaje:** aumenté diversidad, pero no resolví el desbalance de clases.

**En pantalla:** un gráfico pequeño de cantidades de entrenamiento por tipo y una tira original → transformación → compositing. Destacar p(compositing)=0,35; DTD en el 90 % de los fondos de esa rama, no del total de imágenes.

**Guion oral:** «El d4 quedó menos representado y las clases combinadas tienen diferencias de frecuencia importantes. Usé métricas macro para que las clases pequeñas no desaparecieran del análisis, pero eso no balancea la función de pérdida. Las transformaciones simulan cambios de posición, tamaño, orientación e iluminación. El compositing busca disminuir la dependencia del fondo. Solo se aplica en entrenamiento y la caja se transforma con la imagen. Los rangos se eligieron de forma heurística y se inspeccionaron visualmente; no medí por separado el aporte de cada transformación.»

**Visual:** tres variantes grandes; evitar mosaicos de 16 imágenes. Mostrar que la máscara puede conservar parte del fondo, sin llamarla segmentación perfecta. El pipeline completo y su aleatoriedad van a respaldo.

**Transición:** «Con los datos preparados, paso a cómo la red produce la predicción.»

**Frase conceptual:** «La augmentación introduce variaciones que quiero que el modelo tolere. En detección, la clase debe mantenerse cuando la transformación preserve el resultado legible, pero la caja tiene que moverse con el objeto.»

**Para profundizar:** es una forma de regularización mediante datos, no una creación de nuevas observaciones independientes del mundo real. Las transformaciones demasiado intensas pueden borrar o volver ambiguo el número y dejar de preservar la etiqueta. La supervisión geométrica exige coherencia imagen–bbox; no basta declarar invariancia. Con CE sin pesos de clase, las categorías frecuentes aportan más términos a la pérdida acumulada. Macro F1 cambia la evaluación, no ese mecanismo de entrenamiento. Los rangos y probabilidades se eligieron heurísticamente y no hay una ablation que aísle sus beneficios.

## Diapositiva 8 Arquitectura completa

**Mensaje:** una sola pasada combina extracción, fusión y predicción.

**En pantalla:** imagen → backbone residual → neck FPN/PAN → tres heads → selección de una candidata. Aproximadamente 10,19 millones de parámetros.

**Guion oral:** «Ahora tomemos una de estas imágenes y sigamos su recorrido. Primero pasa por un extractor de características, el backbone. Después combino características de distintas resoluciones en el neck. Finalmente, los heads proponen cajas y clases, y elijo una salida. Todo ocurre en una misma red. Cuando hable de tres escalas, me voy a referir a tres resoluciones internas de características, no a tres fotos ni a tres modelos.»

**Visual:** diagrama de cinco bloques. Se reutiliza en las siguientes slides como minimapa, resaltando el bloque activo. No incluir aquí todas las dimensiones ni la pérdida.

**Transición:** «El primer cambio ocurre en la resolución y en los canales.»

**Frase conceptual:** «Una red convolucional aprovecha la estructura espacial: aplica los mismos filtros en distintas posiciones y aprende patrones locales que se combinan en capas sucesivas. Por eso es una elección razonable para formas, bordes y números en imágenes.»

**Para profundizar:** la conectividad local y los pesos compartidos introducen un sesgo inductivo espacial y evitan una conexión independiente entre cada píxel y toda la capa siguiente. No garantizan invariancia a rotación o escala. La equivariancia a traslación tampoco es exacta para cualquier desplazamiento con padding y submuestreo. Compartir el extractor entre caja y clase permite aprender características útiles para ambas tareas, aunque puede haber competencia entre sus gradientes.

## Diapositiva 9 Backbone residual

**Mensaje:** disminuye la resolución espacial y aumenta la cantidad de canales.

**En pantalla:** 320²×3 → stem 160²×32 → 80²×64 → 40²×128 → 20²×256 → 10²×512. Bajo las etapas: 1, 2, 2 y 1 bloques residuales.

**Guion oral:** «La imagen entra con tres canales. Después de las primeras convoluciones, la resolución espacial se reduce y aumenta la cantidad de canales de características. Se ve en esta secuencia: cada etapa trabaja con mapas más pequeños y más canales. La reducción se hace con convoluciones de stride dos, sin pooling. El bloque básico combina convolución, BatchNorm y SiLU. Acá amplié un bloque residual: transforma la entrada con dos convoluciones y después le suma la entrada original. Esa conexión ofrece una ruta directa para la información y los gradientes. El backbone implementado es residual; las dimensiones quedan en el gráfico para seguir el recorrido.»

**Nota para preguntas:** si aparece CSPStage en una captura de código, aclarar que el nombre no corresponde a una implementación CSP. No introducir esa discrepancia como tema adicional si la slide no muestra código.

**Frase conceptual:** «BatchNorm normaliza activaciones durante entrenamiento y aprende su escala y desplazamiento; SiLU agrega la no linealidad. La conexión residual permite aprender una modificación de la entrada, en vez de obligar al bloque a reconstruir toda la representación.»

**Para profundizar:** en convoluciones, BatchNorm calcula estadísticas por canal sobre el minibatch y dimensiones espaciales; en evaluación usa las estadísticas acumuladas. Puede facilitar la optimización y aportar regularización, pero no garantiza generalización. SiLU es `x·sigmoid(x)`: una activación suave que permite transformaciones no lineales; no se probó superioridad frente a ReLU en este proyecto. Para un residual `y=x+F(x)`, la derivada contiene una ruta identidad, lo que puede facilitar la propagación del gradiente. Los canales 32/64/128/256/512 y los bloques 1/2/2/1 son elecciones de capacidad, no resultados de una búsqueda arquitectónica. Stride 2 aprende el submuestreo, pero puede perder detalle; no es automáticamente mejor que pooling.

**Visual:** ampliar un solo bloque `x → Conv1×1 → Conv3×3 → +x`; señalar reducción de canales a la mitad dentro del residual. No usar flechas de concatenación para la suma residual.

**Transición:** «Para localizar y leer números pequeños no conviene quedarnos únicamente con el mapa más profundo.»

## Diapositiva 10 Fusión de escalas

**Mensaje:** los heads reciben información combinada de distintos niveles.

**En pantalla:** tres filas 40×40, 20×20, 10×10. Ruta FPN descendente y PAN ascendente con flechas diferenciadas.

**Guion oral:** «Si usara solamente el último mapa, trabajaría con una resolución espacial muy baja. Por eso combino niveles. Sigamos esta flecha: aumento la resolución del mapa profundo, lo concateno con el de una etapa anterior y aplico una convolución. Repito el proceso hacia el mapa de mayor resolución; esa es la ruta tipo FPN. Después recorro el camino inverso, reduciendo resolución y volviendo a combinar características: es la ruta tipo PAN. Al final quedan tres mapas que incorporan información de distintos niveles. No son tres detectores especializados de antemano por tamaño; en mi entrenamiento los tres reciben supervisión del mismo dado.»

**Visual:** conexiones exactas: p5→lat5=n5; up(n5)+lat4→fuse4=n4; up(n4)+lat3→fuse3=n3; down(n3)+n4→pan4; down(pan4)+n5→pan5. En este listado «+» representa concatenación; en el dibujo usar explícitamente `concat`, no el símbolo de suma. Proyecciones laterales 1×1, fusión 3×3.

**Transición:** «Ahora sí podemos interpretar qué produce cada celda.»

**Fundamento:** las capas profundas tienen un campo receptivo mayor y menor resolución espacial; las menos profundas conservan más detalle de posición. FPN/PAN combina esas representaciones. La concatenación conserva ambos conjuntos de canales para que la convolución posterior aprenda su mezcla; no es una suma residual. El fundamento multiescala no prueba una especialización efectiva por tamaño ni una ventaja medida frente a una sola escala: esa comparación queda pendiente.

## Diapositiva 11 Salidas y selección de candidata

**Mensaje:** se elige una caja y su clase entre 2.100 candidatas.

**En pantalla:** `65 = 4 caja + 1 objectness + 60 clases`; `40² + 20² + 10² = 2.100`; fórmula `s_i = sigmoid(o_i) × max softmax(z_i)` y `i* = argmax_i s_i`.

**Guion oral:** «Ampliemos una celda. Tiene 65 salidas: cuatro números para la caja, uno para objectness y 60 para las clases. Objectness puntúa si esa celda corresponde al objeto. Aplico sigmoide a ese valor y softmax a las clases, y me quedo con la clase más probable. Para ordenar las propuestas multiplico ambos valores. En este ejemplo, A tiene más objectness, pero B tiene un producto mayor: gana B. Hago esa comparación entre las 2.100 candidatas de los tres mapas y devuelvo una sola caja con su clase. No estoy promediando cajas, y este score no mide directamente la IoU ni garantiza un acierto.»

**Ejemplo didáctico:** A: 0,90×0,40=0,36; B: 0,70×0,80=0,56. Se elige B. Rotular como ejemplo, no como salida medida.

**Frase conceptual:** «Uso sigmoide porque objectness tiene un objetivo binario por celda. Para la clase uso softmax porque la anotación elige una entre 60 categorías mutuamente excluyentes.»

**Para profundizar:** softmax normaliza los logits para sumar uno; no certifica calibración ni detecta por sí sola clases desconocidas. BCE se calcula con logits y CE recibe logits sin aplicar manualmente softmax durante la pérdida, por estabilidad numérica. En inferencia sí se transforman para construir el score. Las sigmoides de ancho y alto acotan las dimensiones normalizadas de la caja, pero esa parametrización también puede saturarse y no fue comparada con otras. No confundir los cuatro parámetros de caja con probabilidades. El argmax global responde al alcance de una salida; no es una solución general a escenas vacías o con varios objetos.

**Visual:** revelar primero una celda, luego las tres grillas y finalmente las dos candidatas. Una caja de 40×40 celdas no significa una bbox fija de 8×8 píxeles: sus dimensiones se predicen con sigmoide respecto del tamaño completo de la entrada.

**Transición:** «Para que esas salidas tengan sentido, necesito definir qué superviso durante el entrenamiento.»

## Diapositiva 12 Asignación de objetivos y pérdida

**Mensaje:** caja y clase se aprenden en tres celdas positivas por imagen.

**En pantalla:** centro real sobre tres grillas; una celda positiva por grilla. `L = 5 L_bbox + L_obj + L_clase`.

**Guion oral:** «Hasta acá vimos cómo sale una predicción. Para entrenarla, tomo la caja anotada y ubico su centro en cada grilla. Esas tres celdas son positivas. Ahí la red aprende caja y clase; en las demás aprende objectness cero. La pérdida reúne esos tres objetivos. Para comparar cajas, IoU mide el área compartida dividida por el área de su unión. Uso GIoU porque también aporta información cuando no se superponen. Para objectness uso entropía cruzada binaria y para clase, entropía cruzada entre las 60 opciones. Promedio los términos entre escalas y doy peso cinco al de caja, uno de los valores que comparé en la búsqueda.»

**Visual:** colores distintos para positivo, negativo y caja real. Las grillas pueden ser esquemáticas y deben decirlo; no dibujar una grilla pequeña como si fuera literalmente 40×40. Una miniatura con cajas sin solapamiento explica por qué GIoU aporta información adicional.

**Transición:** «La pérdida permite ajustar los pesos. Para elegir entre modelos, además necesito definir qué voy a considerar un acierto.»

**Frase conceptual:** «Cada término corrige un aspecto distinto: GIoU la geometría, BCE la presencia en las celdas y CE la clase. Con una pérdida solo de clasificación no le estaría enseñando dónde ubicar la caja.»

**Para profundizar:** `GIoU = IoU − |C\(A∪B)|/|C|`, donde C es el menor rectángulo que contiene ambas cajas; se minimiza `1−GIoU`. CE penaliza asignar poca probabilidad a la clase real y BCE modela el objetivo binario de cada celda. Backpropagation calcula cómo afecta cada parámetro a la pérdida y el optimizador actualiza los pesos; la calidad de las anotaciones determina la señal supervisada. Los términos se promedian por escala antes de combinarlos. Peso 5 no significa que el gradiente geométrico sea exactamente cinco veces mayor, porque las pérdidas tienen escalas y derivadas distintas. Se comparó con 3 y 7 en la búsqueda. Marcar tres positivos es una simplificación de asignación; no existe focal loss ni balance especial positivo/negativo de objectness en esta configuración.

## Diapositiva 13 Qué significa acertar

**Mensaje:** una clase correcta con caja incorrecta no cuenta como detección correcta.

**En pantalla:** tres ejemplos: caja y clase correctas; clase correcta y caja incorrecta; caja correcta y clase incorrecta. Recuperar la definición visual de IoU introducida en la pérdida.

**Guion oral:** «Miremos estos tres casos. En el primero, la caja y la etiqueta están bien. En el segundo, la etiqueta coincide, pero la caja está en otro lugar. Ese segundo caso no lo cuento como un acierto completo: exijo etiqueta correcta e IoU de al menos 0,50. Puede ocurrir porque la red clasifica a partir de características de la imagen, no de un recorte posterior de su caja. Para elegir el modelo combiné medidas de localización y F1 macro, que da el mismo peso a cada clase. En ese F1 de selección, una etiqueta mal localizada se reemplaza por rechazo. Para el resultado final reporto también F1 de detección, que cuenta la predicción no emparejada como falso positivo y el objeto no detectado como falso negativo.»

**Visual:** usar referencia verde continua y predicción naranja discontinua. Mostrar primero qué exige un acierto y después las dos formas de F1. No leer una tabla de diez métricas. En un pie legible: ap50_proxy = fracción con IoU≥0,50; map50:95_proxy = promedio de esas fracciones para diez umbrales; no son AP/mAP COCO.

**Aclaración oral del proxy:** «Para comparar localización usé la proporción de cajas que supera distintos umbrales de IoU. Es una medida geométrica; por sí sola no exige acertar la clase.»

**Transición:** «Con ese criterio definido, pude comparar las configuraciones de entrenamiento.»

## Diapositiva 14 Entrenamiento y selección del modelo

**Mensaje:** validación seleccionó el modelo; test quedó fuera de esa elección.

**En pantalla:** búsqueda de 14 configuraciones → entrenamiento final → mejor checkpoint. AdamW, LR 5e−4, WD 5e−4, batch 16; dropout y smoothing desactivados en el final.

**Guion oral:** «Hice una búsqueda de 14 configuraciones. Para comparar sin ejecutar todos los entrenamientos completos, usé el 25 % estratificado de entrenamiento y validación completa. Varié learning rate, weight decay, dropout, label smoothing y peso de caja. Elegí mediante esta combinación: 0,4 para localización, 0,4 para F1 de clase con rechazo y 0,2 para F1 de tipo con rechazo. Di menos peso al tipo porque ya forma parte de la clase combinada; los coeficientes fueron una elección heurística. Después entrené la configuración elegida con todos los datos de entrenamiento y fondos DTD. Quedaron AdamW, learning rate y weight decay de 5e−4, con dropout y smoothing desactivados. Este puntaje compara modelos; el producto de objectness y clase que vimos antes compara candidatas dentro de una imagen.»

**Al señalar la configuración:** mencionar descenso coseno del learning rate, clipping y early stopping sin convertirlos en una lista leída. BatchNorm, augmentación y weight decay quedan como apoyos de regularización; dropout y smoothing fueron alternativas ensayadas, no técnicas activas del final.

**Frase conceptual:** «AdamW adapta las actualizaciones usando estadísticas de los gradientes y aplica por separado el decaimiento de pesos. El scheduler reduce el learning rate durante la corrida; early stopping decide cuándo dejar de entrenar según validación. Son funciones distintas.»

**Para profundizar:** AdamW usa estimaciones de primer y segundo momento de los gradientes; el decaimiento desacoplado no equivale en general a sumar una penalización L2 a la pérdida de Adam. Weight decay desalienta pesos grandes, pero no garantiza eliminar sobreajuste. Gradient clipping limita la norma a 10 para controlar actualizaciones inestables: es una medida de estabilidad, no se presenta como regularizador principal. CosineAnnealingLR recorre de 5e−4 hacia el mínimo configurado 1e−5; detenerse antes del máximo de épocas no implica haber alcanzado ese mínimo. Batch 16 es una elección práctica de memoria y costo, no un valor óptimo demostrado. Dropout y label smoothing se probaron en corridas cortas y quedaron en cero; no se concluye que sean inútiles en general.

**Lectura de la evidencia:** LR, WD y peso de bbox tienen respaldo de comparación entre las configuraciones ensayadas. Los pesos 0,4/0,4/0,2 del score son heurísticos. El grid con subconjunto, entrenamiento corto y una semilla identifica la mejor corrida observada bajo ese protocolo, no el óptimo global. La corrida final cambia también a fondos DTD, por lo que no atribuir toda diferencia al cambio de un hiperparámetro.

**Visual:** tres columnas de flujo; fórmula de selección como franja inferior. Para ilustrar el grid, usar solo comparaciones identificadas y dejar tabla completa en respaldo. El cambio de fondos entre búsqueda corta y final debe quedar visible. Una semilla por configuración, sin barras de error inventadas. No afirmar que se aplicó warm-up.

**Transición:** «Las curvas muestran cuándo dejó de mejorar ese criterio.»

## Diapositiva 15 Curvas de aprendizaje

**Mensaje:** la mejor época no fue la última ni la de menor pérdida de entrenamiento.

**En pantalla:** pérdida train, score de validación y localización. Mejor época 117; fin en 132; paciencia 15.

**Guion oral:** «La pérdida de entrenamiento continuó bajando, pero el score de validación alcanzó su máximo en la época 117. Después de quince épocas sin mejora terminó el entrenamiento. La curva alrededor de 0,71 es la proporción que supera IoU 0,50, no la IoU media. La meseta indica dificultades persistentes de localización, pero por sí sola no identifica si provienen de datos, anotaciones o arquitectura. Con una sola semilla no puedo medir la variación entre entrenamientos.»

**Visual:** redibujar curvas con títulos completos y anotación vertical en 117. No usar doble eje ni una figura con paneles diminutos. No confundir las series históricas de F1 con F1 de detección.

**Transición:** «Conservé el checkpoint de esa época y, sin volver a elegirlo, lo evalué en test.»

**Fundamento:** una pérdida de entrenamiento decreciente indica mejor ajuste al objetivo de entrenamiento, no necesariamente mejor rendimiento fuera de él. Early stopping usa validación como señal para limitar ese ajuste prolongado. El desacuerdo entre curvas puede sugerir sobreajuste, pero no demuestra una causa única, y la curva de score no es una pérdida de validación. Una sola semilla no permite estimar la variabilidad del procedimiento de entrenamiento.

## Diapositiva 16 Resultados finales

**Mensaje:** acertar tipo, resultado y caja es más difícil que reconocer solo el tipo.

**En pantalla:** test n=2.875. Acierto completo 43,83 %; IoU media 0,646; F1 macro de detección de clase 0,399. Gráfico de tipo: 90,16 % sin IoU frente a 66,54 % con IoU≥0,50.

**Guion oral:** «El resultado completo fue correcto en 1.260 de las 2.875 imágenes de test: aproximadamente el 44 %. Ese número exige acertar tanto la clase combinada como la caja. Para entenderlo, miremos estas dos barras: si pregunto solamente por el tipo, el acierto está cerca del 90 %; si además exijo una caja bien localizada, baja a alrededor del 67 %. Leer el resultado agrega otra dificultad. La IoU media fue 0,646 y el F1 macro de detección de clase fue 0,399. Los valores de validación son próximos, pero con una sola corrida no interpreto diferencias pequeñas como evidencia de superioridad.»

**Al exponer:** dejar los valores exactos en pantalla y redondear al hablar. Dar primero el resultado completo, señalar luego las dos barras y recién después los indicadores complementarios. No recitar todos los decimales seguidos.

**Visual:** separar porcentajes de métricas en escala 0–1; no poner IoU y accuracy en una barra común. Comparación completa valid/test en respaldo. Un 72,83 % de cajas supera IoU 0,50, independientemente de su clase; usarlo si se necesita profundizar en localización.

**Transición:** «Los promedios esconden diferencias importantes entre los tipos.»

## Diapositiva 17 Errores por tipo y resultado

**Mensaje:** el d4 concentra dificultades, y muchos errores mantienen el tipo pero cambian el resultado.

**En pantalla:** gráfico de acierto estricto de clase por tipo; recorte d4 y ejemplo de confusión de resultado. Señalar d4 9 % en test y soporte 100.

**Guion oral:** «El caso más difícil fue el d4. Tiene menos ejemplos y una particularidad que se ve acá: según el diseño, el resultado se lee cerca del vértice o junto a la base. Además, algunas perspectivas se parecen a las del d8. Eso ofrece una explicación plausible de su dificultad. En este otro ejemplo, el modelo reconoce el tipo, pero elige otro número visible. Son errores diferentes: uno confunde la forma del dado y el otro la lectura de la cara. Verlos por separado ayuda a pensar qué habría que mejorar.»

**Visual:** no saturar con una matriz 60×60. Si se usa la matriz 6×6, presentarla como clasificación sin condicionar por IoU y destacar únicamente la fila d4. Imágenes con referencia verificada, no elegidas solo por títulos de CSV.

**Transición:** «Y un desacuerdo de cajas tampoco permite culpar automáticamente al modelo.»

## Diapositiva 18 Qué significa IoU cero

**Mensaje:** hay que mirar predicción y referencia para interpretar un desacuerdo.

**En pantalla:** dos casos reales grandes: referencia sobre fondo y predicción sobre fondo. Test: 86 casos, 2,99 %.

**Guion oral:** «Al revisar los casos sin superposición encontré estas dos situaciones. Acá el modelo selecciona fondo: es un fallo de localización. Acá, en cambio, la caja de referencia está sobre el fondo y la predicción encierra el dado. En ambos casos la IoU es cero, pero la explicación es distinta. Esto vuelve a conectar los resultados con la calidad de las anotaciones. La revisión fue visual, no exhaustiva, así que no puedo decir qué proporción de los 86 casos corresponde a cada causa. Las métricas conservan esa limitación.»

**Visual:** no llamar a una predicción completamente correcta solo porque encierra el dado. Verificar por separado tipo y valor. La grilla completa queda en respaldo.

**Transición:** «Finalmente, llevé el mismo modelo a un uso local sobre video.»

## Diapositiva 19 Demo local

**Mensaje:** el checkpoint puede usarse sobre un video o una cámara local.

**En pantalla:** video anotado de 20–30 segundos y nombre `predict_video.py` en pequeño.

**Guion oral:** «Para usar el modelo fuera del notebook preparé este script, que admite videos o una cámara local. Este es el mismo checkpoint que evalué. Acá se ven la caja, la clase y el score.»

**Durante el clip:** señalar una predicción concreta que esté visible, sin anticipar un acierto que no se haya verificado. Dejar unos segundos para observar. Si cambia la etiqueta o aparece un fallo, describirlo sin ocultarlo.

**Al terminar:** «Es una demostración de uso local, no una evaluación nueva sobre video. Sigue devolviendo una sola predicción y todavía no rechaza escenas sin dado.» La publicación web se menciona en el cierre.

**Visual:** clip local probado y captura de respaldo; sin dependencia de internet, consola, mediciones de velocidad ni cambios de cámara durante la defensa. No ocultar un fallo que sea parte del clip elegido; describirlo con naturalidad.

**Transición:** «Con esto, puedo resumir qué quedó resuelto y qué falta mejorar.»

## Diapositiva 20 Conclusiones

**Mensaje:** se construyó un sistema completo y se identificaron sus límites.

**En pantalla:** tres líneas: datos y anotaciones trazables; detector propio y evaluación separada; localización y lectura de la cara como principales desafíos. Dos próximos pasos: revisar anotaciones y comparar mejoras de entrenamiento. Web como ampliación de uso.

**Guion oral:** «Volviendo al objetivo inicial, quedó implementado un sistema que recibe una imagen, propone una caja y estima el tipo y el resultado, con un prototipo para usarlo localmente. El trabajo incluyó construir las etiquetas, revisar cajas, separar grupos visuales y entrenar la red desde cero. La evaluación mostró que reconocer el tipo es más fácil que resolver correctamente toda la tarea. Para continuar, priorizaría la calidad de las anotaciones y experimentos controlados para mejorar las clases más difíciles. Publicarlo en una web facilitaría su uso. El modelo todavía tiene limitaciones claras, y ahora hay un procedimiento para medirlas y comparar mejoras.»

**Cierre:** «Hasta acá la presentación. Podemos profundizar en la arquitectura, las anotaciones o las métricas.» Mantener esta slide durante preguntas, sin sustituirla por una pantalla vacía de agradecimiento.

## Respaldo para preguntas

### Qué respalda cada decisión

| Decisión | Tipo de respaldo | Límite de la afirmación |
| --- | --- | --- |
| Convoluciones, residuales y fusión multiescala | Fundamento arquitectónico | Sin comparación propia con alternativas de backbone o una sola escala. |
| BCE, CE y GIoU | Correspondencia entre objetivo y tarea supervisada | No se compararon todas las pérdidas alternativas; los pesos alteran su interacción. |
| LR, WD, dropout, smoothing y peso de caja | Comparación de configuraciones del grid | Corridas cortas, una semilla y protocolo reducido. |
| 320×320, batch 16, canales y cantidad de bloques | Compromiso práctico de detalle, capacidad y costo | No se demostró optimalidad. |
| Riesgo, augmentación y coeficientes de selección | Reglas heurísticas con propósito explícito | No son probabilidades calibradas ni elecciones óptimas demostradas. |
| 60 clases, entrenamiento desde cero y una instancia | Formulación y alcance del trabajo | No implica superioridad frente a transferencia, multitarea o detección multinstancia. |
| Separación por grupos, test fuera de selección y métricas estrictas | Diseño de evaluación | La garantía se limita a los grupos construidos y las anotaciones disponibles. |

No decir que «todas las decisiones fueron validadas». La defensa debe dejar claro qué se comparó y qué se eligió por fundamento o viabilidad.

| Tema | Respuesta breve | Apoyo visual |
| --- | --- | --- |
| Por qué no usar solamente OpenCV | Se usó para proponer anotaciones; no resuelve tipo y resultado. No hay comparación controlada que demuestre superioridad universal del detector. | Caja clásica y predicción sobre la misma escena, si ambas están disponibles. |
| Por qué una única red de 60 clases | Simplifica el entrenamiento y produce una salida conjunta. No se comparó con una arquitectura jerárquica, por lo que no se afirma que sea óptima. | Dos diagramas conceptuales marcando cuál se implementó. |
| Por qué no fine-tuning | El objetivo fue implementar y estudiar el entrenamiento desde cero. Un modelo preentrenado sería una comparación futura, no un resultado de este trabajo. | Alcance del proyecto. |
| Qué controla el riesgo | Suma de reglas con pesos fijos; priorización, no calibración probabilística. | Tabla completa de pesos y umbrales. |
| Por qué tres escalas | Combinar características con distinto detalle y contexto. No hubo ablation contra una escala ni asignación exclusiva por tamaño. | Diagrama exacto FPN/PAN. |
| Cómo se decodifica una caja | Centro: (sigmoid(t_xy)+índice de celda)/tamaño de grilla; ancho y alto: sigmoid(t_wh), relativos a la entrada. Convertir a esquinas y limitar a [0,1]. | Celda ampliada y fórmula. |
| Por qué no NMS | La inferencia conserva una única candidata global; no intenta devolver varios objetos. | 2.100 candidatas → argmax → una salida. |
| Son iguales los tres scores | No: riesgo prioriza revisión; score de candidata ordena detecciones; score de validación selecciona modelo. | Tabla de tres columnas. |
| Qué significa F1 con rechazo | Caja con IoU<0,50 se transforma en rechazo excluido del promedio: genera FN de la clase real. No equivale a detección F1. | Un caso trabajado con TP, FP y FN. |
| Por qué el mAP no es COCO | Los proxies resumen proporciones de cajas que superan umbrales; no integran una curva precisión-recall ordenada por confianza. | Nombre completo y fórmula del proxy. |
| Se resolvió el desbalance | No. Macro y estratificación mejoran evaluación y representación, pero no reponderan la pérdida por clase. | Distribución por tipo y clases extremas. |
| Se puede reproducir exactamente | Se fijaron algunas semillas, pero no todos los generadores ni versiones. Repeticiones y registro completo quedan pendientes. | Configuración y límites de reproducibilidad. |
| Cómo afectan las cajas erróneas | Pueden afectar entrenamiento y evaluación. La revisión visual no mide su efecto total; requiere corregir y reevaluar, y para entrenamiento comparar otra corrida. | Caso anotado y snapshot histórico. |
| Qué ocurrió con la sincronización | Los manifiestos actuales corrigen coordenadas; eso no modifica lo aprendido. El snapshot histórico conserva 15 cajas de entrenamiento en coordenadas previas al redimensionado. | Antes/después de coordenadas; no prometer efecto despreciable sin medirlo. |
| Qué datos se usaron para seleccionar | Train para ajuste, validación para selección y early stopping; test para evaluación final. | Flujo de decisiones sin flechas de test al entrenamiento. |

## Reglas visuales y de ensayo

Usar fotos y predicciones reales como evidencia. Reservar diagramas esquemáticos para explicar operaciones y rotular los ejemplos numéricos inventados como didácticos. No generar imágenes sintéticas de dados para simular resultados del modelo.

Mantener referencia y predicción con los mismos colores y estilos de línea. Usar trazo discontinuo para una de ellas, para no depender únicamente del color. En arquitectura, distinguir suma residual, concatenación y cambio de resolución con símbolos diferentes.

Cada slide debe tener una conclusión legible antes de que empiece la explicación. Cuerpo de texto orientativamente ≥24 pt; etiquetas de gráficos ≥18–20 pt. Si no entra, reducir contenido o pasarlo a respaldo, no reducir toda la tipografía. Las dimensiones de tensores se escriben siempre como alto × ancho × canales.

Ensayar mirando los gráficos: los tiempos incluyen señalarlos y revelar etapas, no solo leer el guion. Si el ensayo excede 28 minutos, recortar detalles de fuentes, augmentación y configuración; conservar riesgo, arquitectura, evaluación y cierre. No acelerar fórmulas para compensar una introducción larga.

## Ensayo de la narrativa

Hacer primero una pasada sin cronómetro para detectar saltos: ¿se entiende por qué aparecieron las cajas, el riesgo, los grupos y las escalas? Después ensayar con los gráficos y cronometrar. Los párrafos orales no ocupan por sí solos 28 minutos: el presupuesto incluye explicar operaciones y señalar ejemplos. Si la exposición queda corta, desarrollar esos ejemplos; no agregar listas de hiperparámetros para rellenar.

Puntos de control: terminar datos cerca del minuto 9:30; terminar arquitectura y pérdida cerca del 17:30; comenzar test cerca del 22:15; comenzar la demo cerca del 26:15. Reservar el último minuto para una conclusión completa.

En riesgo, recorrer una vez la suma y explicar el significado de 30 y 50. En FPN/PAN, seguir una ruta completa con el puntero antes de mostrar la otra. En heads, resolver el producto de A y B antes de decir quién gana. En resultados, dejar que se vean las dos barras antes de explicar su diferencia. Esas pausas ayudan a comprender y son parte del tiempo de presentación.

No memorizar todas las palabras. Memorizar el propósito de cada slide, el dato que no puede faltar y la transición. Una exposición natural puede variar las frases manteniendo esas tres cosas. Evitar preguntar «¿se entiende?» en cada fórmula; dejar una pausa breve y continuar con un ejemplo concreto.

## Fuentes internas para construir las slides

- Informe vigente: `docs/Informe_Final_Detector_Dados.docx`. El archivo MD antiguo del informe no debe usarse como fuente de métricas finales.
- Riesgo: `src/dice_detector/score_bbox_quality.py`, función de puntuación.
- Arquitectura y decodificación: `src/dice_detector/models/yolo_like.py`.
- Pérdida: `src/dice_detector/losses.py`.
- Entrenamiento: `src/dice_detector/train_detector.py`.
- Configuración final: `configs/experimentos/final_reviewed_dtd_best_hparams.yaml`. La presencia de un campo en YAML no prueba que el entrenador lo use.
- Resultados: `runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/test_evaluation/test_summary.json` y `validation_evaluation/validation_summary.json`.
- Demostración: `src/dice_detector/predict_video.py` e `infer.py`.
- Presentación de avances: https://docs.google.com/presentation/d/12kOQglQ1UJozHMwZn_ZfA73iqr9kNTCqOVUAeZXCWMs/edit. Reutilizar recorrido y recursos que sigan vigentes, no métricas históricas como finales.
