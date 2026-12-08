from pathlib import Path
from collections import deque
import matplotlib.pyplot as plt
import numpy as np
import cv2

def imshow(img, new_fig=True, title=None, color_img=False, blocking=False, colorbar=False, ticks=False):
    if new_fig:
        plt.figure()
    if color_img:
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    else:
        plt.imshow(img, cmap='gray')
    plt.title(title)
    if not ticks:
        plt.xticks([]), plt.yticks([])
    if colorbar:
        plt.colorbar()
    if new_fig:
        plt.show(block=blocking)

base = Path(__file__).resolve().parent
data = base / "Data"
out = base / "Output"
out.mkdir(parents=True, exist_ok=True)

ventana_frames = 5
for nombre_video in ("ruta_1.mp4", "ruta_2.mp4"):
    entrada = data / nombre_video
    salida = out / f"{entrada.stem}_carril.mp4"
    cap = cv2.VideoCapture(str(entrada))
    if not cap.isOpened():
        cap.release()
        raise FileNotFoundError(f"No se pudo abrir el video: {entrada}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    alto_roi = height - int(0.60 * height)
    hough_threshold = 20
    min_line_length = alto_roi // 10
    max_line_gap = alto_roi // 2

    puntos = np.array([[
        ((0.10 * width), height),
        ((0.45 * width), (0.60 * height)),
        ((0.55 * width), (0.60 * height)),
        ((0.95 * width), height),]], dtype=np.int32)
    mascara = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mascara, puntos, 255)

    video_out = cv2.VideoWriter(
        str(salida), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height)
    )
    if not video_out.isOpened():
        cap.release()
        video_out.release()
        raise OSError(f"No se pudo crear el video de salida: {salida}")

    historial_pares = deque(maxlen=ventana_frames)
    frames_sin_par = 0
    numero_frame = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        mostrar_etapas = numero_frame == 0
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_suave = cv2.GaussianBlur(frame_gray, (5, 5), 0)

        pixeles_roi = frame_suave[mascara > 0].reshape(-1, 1)
        umbral_otsu, _ = cv2.threshold(
            pixeles_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        bordes = cv2.Canny(frame_suave, umbral_otsu / 2, umbral_otsu)
        if mostrar_etapas:
            imshow(bordes, title="Canny en todo el frame", blocking=True)
            imshow(mascara, title="Máscara de la región de interés", blocking=True)

        bordes_roi = cv2.bitwise_and(bordes, mascara)
        if mostrar_etapas:
            imshow(bordes_roi, title="Canny dentro de la ROI", blocking=True)

        segmentos = cv2.HoughLinesP(bordes_roi, rho=1, theta=np.pi / 180,
                                    threshold=hough_threshold,
                                    minLineLength=min_line_length,
                                    maxLineGap=max_line_gap)
        
        imagen_segmentos = frame.copy()
        if segmentos is not None:
            for x1, y1, x2, y2 in segmentos.reshape(-1, 4):
                cv2.line(imagen_segmentos, (x1, y1), (x2, y2), (0, 0, 255), 2)
        if mostrar_etapas:
            imshow(imagen_segmentos, title="Segmentos detectados por HoughLinesP", color_img=True, blocking=True)

        x_izq, y_izq = [], []
        x_der, y_der = [], []
        if segmentos is not None:
            for x1, y1, x2, y2 in segmentos.reshape(-1, 4):
                if y1 == y2:
                    continue

                pendiente_segmento = (x2 - x1) / (y2 - y1)
                if x1 < width / 2 and x2 < width / 2 and pendiente_segmento < 0:
                    x_izq.extend((x1, x2))
                    y_izq.extend((y1, y2))
                elif x1 > width / 2 and x2 > width / 2 and pendiente_segmento > 0:
                    x_der.extend((x1, x2))
                    y_der.extend((y1, y2))

        modelo_izq = None
        modelo_der = None
        if len(x_izq) >= 2:
            modelo_izq = tuple(np.polyfit(y_izq, x_izq, 1))
        if len(x_der) >= 2:
            modelo_der = tuple(np.polyfit(y_der, x_der, 1))

        y_abajo = height - 1
        y_arriba = int(0.62 * height)
        par_valido = None
        if modelo_izq is not None and modelo_der is not None:
            m_izq, b_izq = modelo_izq
            m_der, b_der = modelo_der
            x_izq_arriba = m_izq * y_arriba + b_izq
            x_der_arriba = m_der * y_arriba + b_der
            x_izq_abajo = m_izq * y_abajo + b_izq
            x_der_abajo = m_der * y_abajo + b_der

            if x_izq_arriba < x_der_arriba and x_izq_abajo < x_der_abajo:
                par_valido = (modelo_izq, modelo_der)

        if par_valido is not None:
            historial_pares.append(par_valido)
            frames_sin_par = 0
        else:
            frames_sin_par += 1
            if frames_sin_par > ventana_frames:
                historial_pares.clear()

        pares_validos = [par for par in historial_pares if par is not None]
        modelo_izq_suave = (np.mean([par[0] for par in pares_validos], axis=0)
                            if pares_validos else None)
        
        modelo_der_suave = (np.mean([par[1] for par in pares_validos], axis=0)
                            if pares_validos else None)

        linea_izq = None
        linea_der = None
        if modelo_izq_suave is not None:
            m, b = modelo_izq_suave
            linea_izq = (int(np.clip(round(m * y_abajo + b), 0, width - 1)), y_abajo,
                        int(np.clip(round(m * y_arriba + b), 0, width - 1)), y_arriba)
            
        if modelo_der_suave is not None:
            m, b = modelo_der_suave
            linea_der = (int(np.clip(round(m * y_abajo + b), 0, width - 1)), y_abajo,
                        int(np.clip(round(m * y_arriba + b), 0, width - 1)), y_arriba)

        lineas_promediadas = frame.copy()
        for linea, color in ((linea_izq, (0, 255, 0)), (linea_der, (0, 0, 255))):
            if linea is not None:
                x1, y1, x2, y2 = linea
                cv2.line(lineas_promediadas, (x1, y1), (x2, y2), color, 5)
        if mostrar_etapas:
            imshow(lineas_promediadas, title="Rectas promediadas en la ventana de frames", color_img=True, blocking=True)

        resultado = frame.copy()
        for linea in (linea_izq, linea_der):
            if linea is not None:
                x1, y1, x2, y2 = linea
                cv2.line(resultado, (x1, y1), (x2, y2), (255, 0, 0), 8)
        if mostrar_etapas:
            imshow(resultado, title="Resultado final del primer frame", color_img=True, blocking=True)

        video_out.write(resultado)
        numero_frame += 1

    cap.release()
    video_out.release()
    cv2.destroyAllWindows()