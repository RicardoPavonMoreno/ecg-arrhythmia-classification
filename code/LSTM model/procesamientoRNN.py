# preprocess_ecg_to_csv.py

import os
import pandas as pd
import numpy as np
from scipy.signal import butter, filtfilt
from statsmodels.nonparametric.smoothers_lowess import lowess

# ---------- Parámetros ----------
fs = 500           # Frecuencia de muestreo
cutoff = 50        # Corte Butterworth
frac_loess = 0.02  # LOESS
target_len = 5000  # Longitud fija de la señal
output_dir = "../../BaseDatos/ECGData_Suavizados_Yo"  # Carpeta de salida
input_dir = "../../BaseDatos/ECGData_Suavizados"      # Carpeta origen
os.makedirs(output_dir, exist_ok=True)

# ---------- Filtrado Butterworth ----------
def butter_lowpass(signal, cutoff=50, fs=500, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, signal)

# ---------- Ajuste de longitud ----------
def pad_or_trim(signal, target_len=5000):
    if len(signal) > target_len:
        return signal[:target_len]
    elif len(signal) < target_len:
        return np.pad(signal, (0, target_len - len(signal)), 'constant')
    return signal

# ---------- Preprocesado de un CSV ----------
def preprocess_csv_to_csv(input_path, output_path):
    df = pd.read_csv(input_path)
    signal = df.iloc[:, 1].values.astype(np.float32)  # segunda columna

    # Filtrado
    filtered = butter_lowpass(signal, cutoff=cutoff, fs=fs)
    baseline = lowess(filtered, np.arange(len(filtered)), frac=frac_loess, return_sorted=False)
    corrected = filtered - baseline

    # Normalización [-1,1]
    corrected = corrected / np.max(np.abs(corrected))
    corrected = pad_or_trim(corrected, target_len=target_len)

    # Guardar CSV solo con esa columna
    df_out = pd.DataFrame(corrected, columns=[df.columns[1]])
    df_out.to_csv(output_path, index=False)

# ---------- MAIN ----------
if __name__ == "__main__":
    for filename in os.listdir(input_dir):
        if filename.endswith(".csv") and not filename.startswith("._"): 
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            print(f"Procesando {input_path} → {output_path}")
            preprocess_csv_to_csv(input_path, output_path)

    print(f"Todos los CSV preprocesados guardados en {output_dir}")