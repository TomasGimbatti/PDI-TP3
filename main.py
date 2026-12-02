from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import cv2


video_path = Path(__file__).resolve().parent / "Data" / "ruta_1.mp4"
cap = cv2.VideoCapture(str(video_path))

frame_read, frame = cap.read()
cap.release()

frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
plt.imshow(frame_rgb)
plt.show()