#!/usr/bin/env python3

import os
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ============================================================
# CONFIGURACIÓN TIPOGRÁFICA (WORD)
# ============================================================

FONT_FAMILY = "Times New Roman"
FONT_SIZE = 18
TITLE_SIZE = 22
LEGEND_SIZE = 18
TICK_SIZE = 14

# Aplicar globalmente
plt.rcParams["font.family"] = FONT_FAMILY
plt.rcParams["font.size"] = FONT_SIZE


BASE_DIR = "../../BaseDatos"
CSV_DIEGO_DIR = os.path.join(BASE_DIR, "ECGData_Suavizados")
OUT_DIR = Path("outputs/ruido_todos_los_std")


# ============================================================
# FUNCIONES
# ============================================================

def first_csv(path: str) -> Path:
    files = sorted(
        f for f in Path(path).glob("*.csv")
        if f.is_file() and not f.name.startswith(".")
    )
    if not files:
        raise FileNotFoundError(f"No hay CSV válidos en {path}")
    return files[0]


def load_signal(csv_path: Path, preferred_col: str = "II") -> tuple[np.ndarray, str]:
    encodings_to_try = ["utf-8", "latin1", "cp1252", "ISO-8859-1"]
    df = None
    last_error = None

    for enc in encodings_to_try:
        try:
            df = pd.read_csv(
                csv_path,
                engine="python",
                on_bad_lines="skip",
                encoding=enc
            )
            print(f"[OK] CSV leído con encoding: {enc}")
            break
        except UnicodeDecodeError as e:
            last_error = e

    if df is None:
        raise ValueError(
            f"No se pudo leer {csv_path.name} con ninguna codificación. Último error: {last_error}"
        )

    if preferred_col in df.columns:
        col = preferred_col
        series = pd.to_numeric(df[col], errors="coerce")
    else:
        num_df = df.apply(pd.to_numeric, errors="coerce")
        valid_cols = [c for c in num_df.columns if num_df[c].notna().any()]
        if not valid_cols:
            raise ValueError(f"No hay columna numerica util en {csv_path.name}")
        col = str(valid_cols[0])
        series = num_df[valid_cols[0]]

    signal = series.dropna().to_numpy(dtype=np.float32)
    if len(signal) < 10:
        raise ValueError(f"Señal demasiado corta en {csv_path.name}")

    return signal, col


def add_noise(signal: np.ndarray, noise_std: float) -> np.ndarray:
    noise = np.random.normal(0, noise_std, signal.shape)
    return signal + noise


def plot_original_vs_noisy(
    original: np.ndarray,
    noisy: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    n = min(500, len(original))
    idx = np.arange(n, dtype=np.int32)
    x = idx

    fig, ax = plt.subplots(figsize=(14, 4))

    ax.plot(x, original[idx], linewidth=0.9, label="Original")
    ax.plot(x, noisy[idx], linewidth=0.9, alpha=0.85, label="Con ruido")

    # TIPOGRAFÍA CORRECTA
    ax.set_title(title, fontsize=TITLE_SIZE)
    ax.set_xlabel("Muestra", fontsize=FONT_SIZE)
    ax.set_ylabel("Valor", fontsize=FONT_SIZE)

    ax.tick_params(axis='both', labelsize=TICK_SIZE)

    ax.legend(loc="upper right", fontsize=LEGEND_SIZE)

    ax.grid(alpha=0.25)

    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)  # 🔥 importante para Word
    plt.close(fig)


def sanitize_std(std: float) -> str:
    return f"{std:.2f}".replace(".", "_")


def process_dataset(
    dataset_name: str,
    csv_path: Path,
    signal: np.ndarray,
    col: str,
    std_values: list[float],
) -> list[Path]:
    dataset_dir = OUT_DIR / dataset_name.lower()
    dataset_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    print(f"\n[{dataset_name}] CSV usado: {csv_path.name} (columna {col})")

    for noise_std in std_values:
        noisy_signal = add_noise(signal, noise_std)
        out_file = dataset_dir / f"{dataset_name.lower()}_std_{sanitize_std(noise_std)}.png"
        title = f"{csv_path.name} | std={noise_std:.2f}"
        plot_original_vs_noisy(signal, noisy_signal, title, out_file)
        generated.append(out_file)
        print(f"[OK] {out_file}")

    return generated


def main() -> None:
    np.random.seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    diego_csv = first_csv(CSV_DIEGO_DIR)
    diego_signal, diego_col = load_signal(diego_csv, preferred_col="II")

    diego_stds = [float(v) for v in range(3, 20, 1)]
    diego_generated = process_dataset("diego", diego_csv, diego_signal, diego_col, diego_stds)

    print(f"\n[HECHO] Total imagenes: {len(diego_generated)}")


if __name__ == "__main__":
    main()
