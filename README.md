# PDI – TP3: Detección de carril

Trabajo Práctico N°3 de **Procesamiento de Imágenes I** – Tecnicatura Universitaria en Inteligencia Artificial (FCEIA – UNR).

El script detecta las dos líneas del carril por el que circula un auto en dos videos grabados con una cámara fija en el interior del vehículo, y genera cada video con las líneas resaltadas en **azul**.

![Resultados](img/resultados.png)

## Consigna

- **A.** Detectar automáticamente el carril por el que circula el auto, mediante la detección de las dos líneas que lo delimitan.
- **B.** Generar y guardar los videos con las líneas del carril resaltadas en color azul.

## Estructura del repositorio

```
TP_3/
├── Data/                 # Videos de entrada (ruta_1.mp4, ruta_2.mp4)
├── Output/               # Videos generados (ruta_1_carril.mp4, ruta_2_carril.mp4)
├── img/                  # Imágenes usadas en este README
├── main.py               # Script principal
├── requirements.txt      # Dependencias
├── Informe_PDI_TP3_Nasini_Gimbatti_Longo_Paredes.pdf   # Informe
└── README.md
```

## Instalación

```bash
git clone <url-del-repositorio>
cd TP_3

python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

## Uso

```bash
python main.py
```

El script procesa `Data/ruta_1.mp4` y `Data/ruta_2.mp4` y guarda los resultados en `Output/`:

| Entrada | Salida |
|---|---|
| `Data/ruta_1.mp4` | `Output/ruta_1_carril.mp4` |
| `Data/ruta_2.mp4` | `Output/ruta_2_carril.mp4` |

> **Nota:** para el primer frame de cada video se muestran las imágenes de las etapas intermedias (Canny, máscara de la ROI, bordes en la ROI, segmentos de Hough, rectas promediadas y resultado final). Las ventanas son bloqueantes: hay que cerrar cada una para que el procesamiento continúe.

## Cómo funciona

Para cada frame del video:

1. **Preprocesamiento:** conversión a escala de grises y suavizado gaussiano de 5×5.
2. **Región de interés (ROI):** trapecio definido con `cv2.fillPoly` a partir de porcentajes del ancho y del alto del frame, ubicado delante del auto.
3. **Bordes con Canny:** los umbrales se calculan automáticamente con **Otsu** sobre los píxeles de la ROI (umbral alto = Otsu, umbral bajo = Otsu / 2).
4. **Bordes dentro de la ROI:** `cv2.bitwise_and` entre los bordes y la máscara.
5. **Transformada de Hough probabilística** (`cv2.HoughLinesP`): `minLineLength` y `maxLineGap` se calculan a partir de la altura de la ROI, para unir los tramos de las líneas punteadas.
6. **Separación izquierda / derecha:** según el signo de la inclinación de cada segmento y la mitad de la imagen en la que está.
7. **Ajuste de una recta por lado** con `np.polyfit` (x = m·y + b).
8. **Validación y suavizado temporal:** se acepta el par si las rectas no se cruzan y se promedian los últimos 5 pares válidos.
9. **Dibujo:** las dos rectas se dibujan en azul con `cv2.line` y el frame se guarda con `cv2.VideoWriter`.

![Región de interés](img/roi.png)

## Resultados

| | ruta_1.mp4 | ruta_2.mp4 |
|---|---|---|
| Frames | 221 | 681 |
| Frames con las dos líneas detectadas | 221 | 681 |
| Umbral de Otsu | 151 – 155 | 136 – 150 |
| Segmentos de Hough por frame (promedio) | 13 | 14 |

El análisis completo de cada etapa, los problemas encontrados y las limitaciones están en el [informe](Informe_PDI_TP3_Nasini_Gimbatti_Longo_Paredes.pdf).

## Limitaciones

- La ROI es fija: supone que la cámara no se mueve y que el auto circula centrado en su carril.
- El modelo es de rectas: en curvas cerradas el resultado es sólo una aproximación.
- Algunos valores (umbral de votos de Hough, proporciones de la ROI) se eligieron observando estos videos.

## Dependencias

- `opencv-python`
- `numpy`
- `matplotlib`

## Autores

- Gimbatti Tomás
- Nasini Rodrigo
- Longo Valentino
