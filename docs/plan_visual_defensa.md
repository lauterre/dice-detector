# Plan visual para la defensa del detector de dados

Este documento especifica los gráficos e imágenes que acompañarán al guion de `guion_defensa_final.md`. Es un plan de producción, no una colección de gráficos ya generados. Las fotografías y salidas del modelo se reutilizan como evidencia; los esquemas explicativos se dibujarán con formas editables. No se necesitan imágenes generativas.

## Prioridades de producción

Primero producir los cuatro diagramas de arquitectura y el ejemplo de riesgo: responden directamente a las observaciones del docente. Después preparar métricas y curvas con rótulos correctos. Por último seleccionar y recortar fotografías reales, comprobar legibilidad de cajas y preparar el video local.

| Slides | Visual propuesto | Material disponible | Trabajo pendiente |
| --- | --- | --- | --- |
| 1–2 | Foto grande y salida caja/clase, seis tipos pequeños | Fotos en notebook y video real | Elegir muestra y verificar etiqueta; no inventar ground truth. |
| 3 | Dos fuentes y secuencia de imágenes similares | `docs/figuras/secuencia_video_imagenes_similares.png`; `notebooks/figuras_informe_final.ipynb` | Extraer 3–4 ejemplos propios desde salida del notebook. |
| 4 | Original → máscara → contorno → bbox | Salida embebida en `notebooks/figuras_informe_final.ipynb` | Exportar o reproducir el caso exacto; mantener orden y encuadre. |
| 5 | Riesgo numérico y corrección manual | `reports/manual_bbox_review/manual_overrides_comparison_grid.jpg` | Seleccionar un par antes/después; dibujar por separado el ejemplo didáctico de riesgo 56. |
| 6 | Grupos indivisibles → tres particiones | Manifiestos y tabla de partición del DOCX | Dibujar esquema nuevo. Usar grupos construidos, no videos originales supuestamente conocidos. |
| 7 | Barras de desbalance y tres variantes de augmentation | `reports/augmentation_samples/augmentation_samples_grid.jpg`; notebook | Recortar variantes; regenerar barras de train a partir de datos exactos. |
| 8 | Esquema general de red | Código `models/yolo_like.py` | Diagrama nuevo de cinco bloques. |
| 9 | Backbone con dimensiones y residual ampliado | Código `models/yolo_like.py` | Formas editables y dos revelados, sin animación de píxeles ficticia. |
| 10 | FPN/PAN con conexiones reales | Código `models/yolo_like.py` | Dibujar tres filas espaciales y conexiones identificadas. |
| 11 | Celda de 65 salidas y selección global | Código de decodificación y `predict_single` | Diagrama y dos candidatas numéricas didácticas. |
| 12 | Celdas positivas en tres escalas y tres términos de pérdida | `src/dice_detector/losses.py` | Dibujar centros/targets y rutas a términos de pérdida. |
| 13 | Clasificación correcta frente a detección correcta | Ejemplos reales y definiciones de métricas | Tres casos con leyendas grandes; geometría didáctica si facilita explicación. |
| 14 | Búsqueda → entrenamiento completo → checkpoint | `runs/experimentos/hparam_grid_reviewed/grid_summary.csv` | Gráfico resumido; tabla completa a respaldo. |
| 15 | Curvas limpias con marca en época 117 | `runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/metrics_history.jsonl` | Redibujar series; documentar aliases históricos. |
| 16 | Resultados principales y efecto del requisito de IoU | `test_evaluation/test_summary.json` bajo la carpeta del modelo final | Barras emparejadas solo para métricas comparables. |
| 17 | Rendimiento por tipo y ejemplos de errores | `test_evaluation/test_metrics_by_die_type.csv`, `test_confusion_matrix_type_normalized.png` | Un gráfico y dos fotos; evitar tres gráficos grandes juntos. |
| 18 | Dos causas distintas de IoU cero | `notebooks/auditoria_iou_cero.ipynb` | Elegir un caso de error de referencia y otro de predicción, revisar clase aparte. |
| 19 | Clip anotado y captura de respaldo | `runs/demo/MVI_0920_predicciones.mp4` | Elegir 20–30 s, sin controles del reproductor en captura, probar reproducción local. |
| 20 | Tres conclusiones y dos mejoras | Guion | Texto breve y volver a la imagen inicial si aporta cierre. |

Las rutas abreviadas `test_evaluation/` y `validation_evaluation/` pertenecen a `runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/`.

## Bocetos de los gráficos clave

### Riesgo de revisión

Izquierda: cuadrado de imagen 480×480 con bbox [0,0,384,384]. Centro: cuatro barras acumulativas +20 área, +14 eje, +12 borde, +10 confianza. Derecha: total 56 y banda «prioridad alta». Pie: «Ejemplo didáctico; no representa probabilidad de error». Incluir supuestos en notas del presentador. Un recorte antes/después real puede mostrarse tras revelar el total, sin atribuirle ese puntaje didáctico.

### Arquitectura

Usar el mismo minimapa en slides 8–12. Backbone azul, neck violeta, heads naranja; bloque activo saturado y resto atenuado. Estos colores son de estructura, no de corrección de predicciones.

Backbone: seis rectángulos en secuencia, dimensiones debajo. No usar imágenes de feature maps inventadas como evidencia de qué aprendió la red. Residual ampliado: dos convoluciones y suma con la entrada.

Neck: tres filas, 40×40 arriba, 20×20 en medio, 10×10 abajo. FPN sube visualmente hacia mayor resolución; PAN baja visualmente hacia menor resolución. Rotular con resolución y operación para que «top-down» no dependa de la orientación de la página. Usar nodos `concat`, no cruces ambiguos. Mostrar salidas N3, P4_out y P5_out hacia sus heads.

Heads: barra de 65 componentes resumida como 4/1/60; fórmula de score; tabla A/B con productos 0,36 y 0,56. Mostrar selección argmax, no fusión de cajas. Escribir «score de candidata» en vez de «score» a secas.

### Métricas

En la explicación de aciertos, referencia verde continua y predicción naranja discontinua con borde oscuro. Mantener este código en todos los ejemplos. Los títulos deben decir «clase sin IoU», «clase e IoU≥0,50» o «F1 macro de detección», según corresponda.

En resultados, gráfico de dos barras para tipo aislado 90,16 % y tipo estricto 66,54 %. Acompañar con acierto completo 43,83 % e IoU media 0,646 en elementos separados. No sugerir que son resultados de modelos diferentes: es el mismo checkpoint con distintos criterios.

La taxonomía de test puede usarse en respaldo o reemplazar un gráfico si el ensayo lo permite: 1.260 aciertos completos; 834 solo error de clase; 494 solo error de localización; 287 ambos. Rótulo: categorías respecto de las referencias disponibles, no atribución causal exhaustiva de fallos.

### Curvas y búsqueda

Las curvas necesitan títulos legibles, ejes de época y marcas 117/132. Si se muestra una pérdida, indicar si es train o valid; no inventar una serie ausente. `ap50_proxy` debe llevar el subtítulo «fracción con IoU≥0,50». Los historiales conservan nombres de F1 antiguos: verificar su definición antes de relabelar.

Para grid search, no usar una barra llamada «efecto del dropout» si también cambian otros hiperparámetros. Presentar configuraciones concretas y sus scores, sin atribuir efectos causales aislados. La tabla completa de 14 corridas queda como respaldo.

## Recursos que requieren cuidado

- `reports/model_architecture/yololike_dice_architecture.svg` y `.png`: el diagrama antiguo contiene learning rate 1e−3; el final es 5e−4. No reutilizarlo sin corrección. Es preferible rehacer las vistas de arquitectura.
- `training_curves.png`: reutilizable como referencia, pero denso para proyección. Preferir una versión redibujada con títulos completos.
- `test_confusion_matrix_class60.png`: útil como respaldo digital; demasiado densa para explicación principal en proyector.
- `test_errors_grid.png`, `reports/bbox_samples/bbox_sample_grid.png` y `reports/dados480_bbox_review/random_bboxes_grid.jpg`: elegir casos, no proyectar mosaicos completos ilegibles.
- El notebook de figuras contiene imágenes embebidas. No asumir que cada salida ya existe como PNG independiente.
- La presentación de avances contiene métricas históricas; no transferirlas al resultado final.

## Control antes de producir la presentación

### Apoyos visuales para las justificaciones conceptuales

- Slide 2: mostrar `d20_13 → tipo d20 / resultado 13`, no dos cabezas de clasificación inexistentes. Señalar «60 categorías válidas».
- Slide 4: una lupa sobre el número junto a 320×320 ilustra el compromiso detalle/costo. No atribuir un ahorro medido ni una ventaja experimental de esa resolución.
- Slide 7: mostrar que rotar la imagen mueve la bbox; la etiqueta se conserva solamente si sigue siendo legible. Separar diversidad visual de balance de frecuencias.
- Slide 9: un filtro compartido sobre dos posiciones ilustra la convolución. En el bloque ampliado, añadir `Conv → BN → SiLU` y la ruta identidad del residual. Estadísticas de entrenamiento/evaluación de BN y curva de SiLU quedan en respaldo.
- Slide 10: rotular «detalle espacial» y «contexto» sin asignar de forma rígida cada head a un tamaño de dado. Concat debe diferenciarse de la suma residual.
- Slide 11: sobre objectness escribir «objetivo binario» y sobre las clases «una entre 60». Mantener el ejemplo del producto; las explicaciones no deben ocupar un cuarto panel.
- Slide 12: conectar cada término de la pérdida con lo que supervisa: geometría, presencia, categoría. La fórmula detallada de GIoU queda en respaldo; el dibujo de cajas explica su motivación.
- Slide 14: agrupar técnicas por función: actualización adaptativa (AdamW), control de pesos (weight decay), tamaño de paso (scheduler), estabilidad (clipping) y parada según validación (early stopping). Es una guía para las notas, no cinco párrafos visibles. No dibujar una curva que llegue a LR mínimo si la corrida se detuvo antes.

La tabla que distingue fundamento, experimento y heurística queda en respaldo. En el recorrido principal, una frase breve de justificación acompaña al gráfico correspondiente. No añadir texto pequeño a todas las slides para mostrar toda la teoría a la vez.

- Confirmar guion de 28 minutos mediante ensayo, no solo por cantidad de slides.
- Verificar que cada ejemplo tenga split, referencia y checkpoint identificables.
- Comprobar las sumas del riesgo con todas las reglas que se activarían, incluidas señales correlacionadas.
- Distinguir riesgo, score por candidata y score de validación con títulos diferentes.
- Mantener una definición de formas de tensor, alto × ancho × canales, en todos los diagramas.
- Incluir las referencias técnicas al pie de las slides pertinentes y una lista completa en respaldo.
- Mantener todos los resultados sin intervalos como resultados de esa corrida; no dibujar errores estándar inventados.
- Probar las slides en tamaño de proyección; las etiquetas deben ser legibles sin zoom.

## Cambios incorporados por la supervisión

La supervisión técnica verificó el backbone residual, el argmax global sin NMS, la pérdida promediada entre escalas y las tres definiciones de F1. El ejemplo de riesgo se corrigió para incluir la penalización por eje, que no puede ignorarse cuando la geometría la activa.

La supervisión narrativa propuso anticipar la red desde el inicio, reservar el bloque central para arquitectura y aprendizaje, y llevar tablas completas a respaldo. Se fusionaron introducción/pipeline y desbalance/augmentación para incorporar una vista general de arquitectura y una slide específica de IoU cero sin aumentar el total de 20.

La supervisión visual identificó recursos disponibles y advirtió sobre un diagrama antiguo con learning rate desactualizado. El plan prioriza fotos reales grandes, diagramas de operaciones editables y curvas redibujadas; las matrices densas quedan fuera del recorrido principal.
