# Detector de dados: demo web

Demo de fotos y cámara en vivo del modelo final del proyecto de Aprendizaje Profundo de Lautaro Terreno.
Una imagen, un dado principal, una caja y una etiqueta tipo-resultado.

## Publicar en Streamlit Community Cloud

- Repositorio: `lauterre/dice-detector`
- Rama de despliegue: `demo-web`
- Archivo de entrada: `app.py`
- Python: **3.11** (Advanced settings)
- Las fotos no requieren secretos ni GPU. El video puede necesitar TURN (ver abajo).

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
- Cámara en vivo experimental por WebRTC, sin audio. Solicita la cámara trasera y limita resolución y frecuencia para compartir CPU. No se promete fluidez ni capacidad multiusuario ilimitada.
- La app procesa las fotos en memoria y no implementa almacenamiento persistente de imágenes.
  La infraestructura de alojamiento tiene sus propias políticas. No subir información personal.
- Hasta 10 MB y 20 megapíxeles. JPG, PNG o WebP. Captura de cámara sujeta a permisos del navegador.

La rama de despliegue contiene únicamente la demo y no reemplaza el código del proyecto.

## Cámara en vivo y conexión TURN

Abrir la app por HTTPS, elegir **Cámara en vivo**, pulsar **START** y permitir cámara.
**STOP** termina la transmisión. La app no implementa grabación. La predicción usa
el mismo modelo final, sin seguimiento temporal: entre inferencias se repite la
última imagen analizada, sin trasladar una caja vieja a una imagen nueva.

Sin credenciales, usa STUN y una conexión directa. Algunas redes y Streamlit Community
Cloud pueden bloquear esa conexión. Si queda conectando, configurar un servicio TURN.
No se creó ni contrató un servicio TURN automáticamente.

La versión instalada admite Cloudflare Realtime TURN con credenciales temporales.
Crear una clave TURN en la cuenta de Cloudflare y agregar estos campos **en Secrets
de Streamlit**, a nivel raíz (nunca en GitHub):

```toml
CLOUDFLARE_TURN_KEY_ID = "id-de-tu-clave"
CLOUDFLARE_TURN_KEY_API_TOKEN = "token-de-tu-clave"
```

Reiniciar la app tras configurarlos. El token de API permanece en el servidor;
el navegador recibe únicamente credenciales temporales de conexión. Revisar cuotas
y costos del proveedor antes de activarlo. El relay transporta el tráfico cifrado.

Validación pendiente de despliegue: probar desde Android/iOS, con Wi-Fi y datos
móviles, comprobar que STOP apaga la cámara y que al pasar a fotos termina el video.
Los tests locales de procesamiento no validan la conectividad real del navegador.

Referencia: https://whitphx.github.io/streamlit-webrtc/deployment/
