# Detector de dados: demo web

Demo de fotos del modelo final del proyecto de Aprendizaje Profundo de Lautaro Terreno.
Una imagen, un dado principal, una caja y una etiqueta tipo-resultado.

## Publicar en Streamlit Community Cloud

- Repositorio: `lauterre/dice-detector`
- Rama de despliegue: `demo-web`
- Archivo de entrada: `app.py`
- Python: **3.11** (Advanced settings)
- No requiere secretos ni GPU.

Crear la aplicación en https://share.streamlit.io/ y autorizar el acceso al repositorio.
El dominio público se asigna al desplegar. Probar desde el celular antes de compartir el QR.

## Ejecutar localmente el paquete de despliegue

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

El paquete se arma desde el repositorio de trabajo con `python scripts/build_web_demo.py`.
Incluye una copia exacta del código de inferencia y los mismos tensores del checkpoint
final. Se excluyen los datos, informes y metadatos de entrenamiento que no necesita la demo.
`model_manifest.json` registra los hashes para comprobar su procedencia.

## Límites

- El modelo siempre propone una salida, aunque no haya un dado.
- El score no es una probabilidad calibrada de acierto.
- En test: 43,83 % de acierto conjunto de clase y localización (IoU ≥ 0,50).
- Sin anotaciones de referencia, la demo no calcula IoU de las fotos subidas.
- Se procesan imágenes en CPU; no se promete video en tiempo real ni capacidad multiusuario ilimitada.
- La app procesa las fotos en memoria y no implementa almacenamiento persistente de imágenes.
  La infraestructura de alojamiento tiene sus propias políticas. No subir información personal.
- Hasta 10 MB y 20 megapíxeles. JPG, PNG o WebP. Captura de cámara sujeta a permisos del navegador.

La rama de despliegue contiene únicamente la demo y no reemplaza el código del proyecto.
