import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from statsmodels.nonparametric.smoothers_lowess import lowess
import cv2

# ---------- Parámetros ----------
fs = 500  # frecuencia de muestreo 

ruta_ref = "../../BaseDatos/ECGData_ImgSuavizadas_299_299_EscalaGrises/00003_02.png"
img_ref = cv2.imread(ruta_ref, cv2.IMREAD_GRAYSCALE)

# ---------- Cargar CSV ----------
df = pd.read_csv("../../BaseDatos/ECGData_Suavizados/00003.csv")

# Usar solo el segundo canal (II)
signal = df["II"].values

# ---------- 1. Filtro Butterworth ----------
def butter_lowpass_filter(signal, cutoff=50, fs=500, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, signal)

filtered = butter_lowpass_filter(signal, 50, fs)

# ---------- 2. Eliminación baseline (LOESS) ----------
baseline = lowess(filtered, np.arange(len(filtered)), frac=0.02, return_sorted=False)
corrected = filtered - baseline

# ---------- 3. Mostrar como imagen ----------
# ---------- Comparación señales ----------

size = 299
dpi = 50

plt.figure(figsize=(size/dpi, size/dpi), dpi=dpi, facecolor="black")

# señal en blanco y más fina
plt.plot(corrected, color="white", linewidth=0.5)

ax = plt.gca()
ax.set_facecolor("black")

# eliminar márgenes completamente
plt.margins(0)
plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

plt.axis("off")

plt.savefig(
    "ecg_channel_II_processed.png",
    dpi=dpi,
    facecolor="black"
)

plt.close()

plt.figure(figsize=(10,3))
plt.imshow(img_ref, cmap="gray")
plt.title("Imagen referencia dataset")
plt.axis("off")
plt.show()

