import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from statsmodels.nonparametric.smoothers_lowess import lowess

# ---------- Parámetros ----------
fs = 500  # frecuencia de muestreo
cutoff = 50  # frecuencia de corte del filtro Butterworth
frac_loess = 0.02  # parámetro LOESS
img_size = 299  # tamaño final de la imagen
dpi = 100  # resolución de la imagen
linewidth = 0.5  # grosor de la línea blanca

input_folder = "../../BaseDatos/ECGData_Suavizados"  # carpeta con CSV
output_folder = "../../BaseDatos/ECGData_Img_Procesadas_Yo"  # donde guardar PNG

os.makedirs(output_folder, exist_ok=True)

# ---------- Función de filtrado ----------
def butter_lowpass_filter(signal, cutoff=50, fs=360, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, signal)

# ---------- Recorrer todos los CSV ----------
for filename in os.listdir(input_folder):
    if filename.endswith(".csv") and not filename.startswith("._"):
        csv_path = os.path.join(input_folder, filename)
        print(f"Procesando: {csv_path}")
        df = pd.read_csv(csv_path)
        
        # Usar solo canal II
        signal = df["II"].values
        
        # 1. Filtrado Butterworth
        filtered = butter_lowpass_filter(signal, cutoff=cutoff, fs=fs)
        
        # 2. Eliminación baseline con LOESS
        baseline = lowess(filtered, np.arange(len(filtered)), frac=frac_loess, return_sorted=False)
        corrected = filtered - baseline
        
        # 3. Guardar imagen 299x299 en blanco sobre fondo negro
        plt.figure(figsize=(img_size/dpi, img_size/dpi), dpi=dpi, facecolor="black")
        plt.plot(corrected, color="white", linewidth=linewidth)
        ax = plt.gca()
        ax.set_facecolor("black")
        plt.margins(0)
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        plt.axis("off")
        
        output_path = os.path.join(output_folder, filename.replace(".csv", "_02.png"))
        plt.savefig(output_path, dpi=dpi, facecolor="black")
        plt.close()
        
        print(f"Procesado: {filename} → {output_path}")