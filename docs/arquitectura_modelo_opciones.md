# Opciones de arquitectura del modelo

## Contexto

El objetivo final es detectar un dado principal por imagen/frame, producir una bounding box y clasificar:

- tipo de dado: `d4`, `d6`, `d8`, `d10`, `d12`, `d20`;
- resultado visible.

La restriccion del proyecto es entrenar desde cero. No se usan pesos preentrenados ni fine-tuning de YOLO, aunque si se replican ideas arquitectonicas de detectores single-stage.

## Opcion A: detector unico con clase combinada

La red predice bbox, objectness y una clase combinada:

```text
dado_resultado
```

Ejemplos:

```text
d6_4
d12_8
d20_16
```

Luego se derivan `die_type` y `face_value` separando el string de clase.

### Ventajas

- Pipeline simple y end-to-end.
- Una sola red para entrenar, validar y desplegar.
- Coherente con el planteo YOLO-like: bbox y clase en una pasada.
- Evita propagacion de errores entre etapas.
- Comparte features entre dados y resultados, util cuando el dataset efectivo es chico por correlacion entre frames.
- Facil de reportar: mAP por clase combinada, accuracy de tipo y accuracy de resultado derivadas.

### Desventajas

- Hay 60 clases combinadas, con desbalance.
- No modela explicitamente la jerarquia natural `tipo -> resultado`.
- Confusiones semanticamente distintas quedan en el mismo espacio: `d12_8 -> d20_8` y `d12_8 -> d12_9`.

### Riesgos

- Overfitting a fondos y condiciones de captura.
- Clases raras con bajo recall.
- Long-tail entre resultados.
- Errores finos entre caras visualmente parecidas.

## Opcion B: detector + clasificador jerarquico

Pipeline:

1. Detector generico localiza "dado".
2. Se recorta el crop.
3. Un clasificador predice tipo de dado.
4. Un clasificador especifico por tipo predice resultado.

### Ventajas

- El detector localiza una sola categoria: `dado`.
- La clasificacion queda semanticamente organizada.
- Cada clasificador de resultado tiene menos clases.
- Permite diagnosticar por etapa: error de bbox, error de tipo, error de resultado.

### Desventajas

- Multiplica modelos, configuraciones y validaciones.
- El error de tipo se propaga: si se elige la rama equivocada, el resultado final queda condicionado por ese error.
- Cada rama ve menos datos; las ramas de dados con pocas imagenes pueden sobreajustar.
- El rendimiento final depende mucho de la calidad del crop.
- Para un proyecto entrenado desde cero, agrega complejidad que puede distraer del objetivo principal.

## Recomendacion

Usar la **opcion A** como arquitectura principal:

```text
YOLO-like propio, entrenado desde cero, con clase combinada dado_resultado.
```

Pero reportar las metricas de forma jerarquica:

- mAP@50 y mAP@50:95 por clase combinada;
- accuracy de clase combinada;
- accuracy de tipo derivada;
- accuracy de resultado derivada;
- matriz de confusion 60x60;
- matriz de confusion agregada por tipo;
- matriz de confusion agregada por resultado;
- recall por clases raras.

Esto permite mantener un modelo simple y defendible, sin perder analisis semantico.

## Posible ablation futura

Si queda tiempo:

- entrenar un clasificador liviano sobre crops reales/revisados;
- comparar accuracy usando crops ground truth vs crops predichos;
- medir cuanto se pierde por localizacion.

Esto serviria como comparacion conceptual con la opcion B, sin convertirla en el camino principal del proyecto.

## Referencias

- YOLO: deteccion unificada con una sola red. https://arxiv.org/abs/1506.02640
- Feature Pyramid Networks: deteccion multiescala. https://arxiv.org/abs/1612.03144
- Focal Loss / RetinaNet: desbalance en detectores densos. https://arxiv.org/abs/1708.02002
- Class-Balanced Loss: long-tail por numero efectivo de muestras. https://arxiv.org/abs/1901.05555
- Multi-task learning survey: aprendizaje compartido entre tareas. https://arxiv.org/abs/2009.09796
