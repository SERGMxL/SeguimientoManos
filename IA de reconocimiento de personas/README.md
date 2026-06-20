# IA de Reconocimiento de Personas, Manos y Letras

Aplicacion de vision por computadora hecha en Python. Usa la camara para detectar personas, contar dedos levantados y reconocer algunas letras estaticas del alfabeto manual con una interfaz por pestanas.

## Funciones

| Pestana | Que hace |
| --- | --- |
| Personas | Detecta personas y dibuja un recuadro verde alrededor del cuerpo. |
| Contador de dedos | Detecta una o dos manos, dibuja puntos, traza el esqueleto y muestra cuantos dedos estan levantados. |
| Letras | Detecta una mano, dibuja los puntos del esqueleto y muestra la letra aproximada que se esta haciendo. |

## Tecnologias

- Python
- OpenCV
- MediaPipe Tasks
- Tkinter
- NumPy

## Requisitos

- Python 3.10 o superior
- Webcam o archivo de video
- Windows, macOS o Linux con acceso a camara

## Instalacion

Clona el repositorio y entra a la carpeta del proyecto:

```powershell
cd "IA de reconocimiento de personas"
```

Crea y activa un entorno virtual:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Instala las dependencias:

```powershell
pip install -r requirements.txt
```

## Modelos necesarios

El proyecto usa modelos locales de MediaPipe guardados en la carpeta `models`:

```text
models/
  hand_landmarker.task
  pose_landmarker_lite.task
```

Sin estos archivos, la deteccion de manos, letras y personas no podra iniciar.

## Uso

Ejecuta la aplicacion con la webcam principal:

```powershell
python detector_personas.py --source 0
```

Usa otro indice si tienes mas de una camara:

```powershell
python detector_personas.py --source 1
```

Tambien puedes usar un video:

```powershell
python detector_personas.py --source .\video.mp4
```

Para detectar personas en una imagen y guardar el resultado:

```powershell
python detector_personas.py --source .\persona.jpg --output .\resultado.jpg
```

## Ajuste de precision

Si aparecen detecciones falsas, sube la confianza:

```powershell
python detector_personas.py --source 0 --confidence 0.7
```

Si la camara no detecta bien manos o personas, baja un poco la confianza:

```powershell
python detector_personas.py --source 0 --confidence 0.45
```

## Letras reconocidas

La pestana `Letras` reconoce formas estaticas comunes:

```text
A, B, C, D, E, F, I, L, O, U, V, W, Y
```

Las letras que necesitan movimiento, como `J` y `Z`, no estan incluidas todavia porque requieren seguimiento temporal de la mano.

## Estructura del proyecto

```text
.
+-- detector_personas.py
+-- requirements.txt
+-- README.md
+-- models/
    +-- hand_landmarker.task
    +-- pose_landmarker_lite.task
```

## Notas

- Manten la mano bien iluminada para mejorar el reconocimiento.
- Coloca la mano completa dentro de la camara para que MediaPipe detecte todos los puntos.
- El reconocimiento de letras es aproximado y se basa en reglas geometricas sobre los puntos de la mano.
