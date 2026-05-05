import os
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# CONFIGURACIÓN
# ============================================================

AUGMENTATION_CONFIG = {
    "rotation_range": 7,
    "width_shift_range": 0.2,
    "height_shift_range": 0.2,
    "zoom_range": 0.20,
    "shear_range": 0.1,
    "fill_mode": "constant",
    "cval": 0
}

EXAMPLES_PER_PARAM = 2
COMBINED_EXAMPLES = 4
DISPLAY_FIGSIZE = (18, 14)

# Configuración tipográfica pensada para Word
FONT_FAMILY = "Times New Roman"
FONT_SIZE = 18
TITLE_PAD = 8


# ============================================================
# UTILIDADES
# ============================================================

def load_image(image_path: str, target_size: Tuple[int, int] | None = None) -> np.ndarray:
    """
    Carga una imagen en escala de grises y la devuelve como array
    con forma (alto, ancho, 1).
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"No existe el archivo: {image_path}")

    img = Image.open(image_path).convert("L")

    if target_size is not None:
        img = img.resize(target_size)

    img_array = np.array(img, dtype=np.uint8)

    # Añadir canal para que Keras lo trate como imagen (H, W, 1)
    img_array = np.expand_dims(img_array, axis=-1)

    return img_array


def ensure_output_dir(output_dir: str) -> None:
    """
    Crea el directorio de salida si no existe.
    """
    os.makedirs(output_dir, exist_ok=True)


def generate_examples(
    image_array: np.ndarray,
    datagen: ImageDataGenerator,
    n_examples: int
) -> List[np.ndarray]:
    """
    Genera n ejemplos aumentados a partir de una única imagen.
    """
    x = np.expand_dims(image_array, axis=0)  # (1, H, W, C)

    examples: List[np.ndarray] = []
    generator = datagen.flow(x, batch_size=1, shuffle=False)

    for _ in range(n_examples):
        batch = next(generator)
        aug_img = batch[0]

        # Limitar a rango válido y convertir a uint8
        aug_img = np.clip(aug_img, 0, 255).astype(np.uint8)
        examples.append(aug_img)

    return examples


def image_for_display(img: np.ndarray) -> np.ndarray:
    """
    Convierte la imagen a formato adecuado para mostrar/guardar.
    Si tiene un solo canal, elimina la dimensión final.
    """
    if img.ndim == 3 and img.shape[-1] == 1:
        return img.squeeze(-1)
    return img


def save_individual_images(
    images: List[np.ndarray],
    titles: List[str],
    output_dir: str
) -> None:
    """
    Guarda cada imagen individualmente con un nombre legible.
    """
    for idx, (img, title) in enumerate(zip(images, titles), start=1):
        safe_title = (
            title.lower()
            .replace(" ", "_")
            .replace("/", "_")
            .replace("(", "")
            .replace(")", "")
            .replace(":", "")
            .replace("á", "a")
            .replace("é", "e")
            .replace("í", "i")
            .replace("ó", "o")
            .replace("ú", "u")
        )

        out_path = os.path.join(output_dir, f"{idx:02d}_{safe_title}.png")
        img_to_save = image_for_display(img)
        Image.fromarray(img_to_save).save(out_path)


def create_global_figure(
    images: List[np.ndarray],
    titles: List[str],
    output_path: str,
    figsize: Tuple[int, int] = DISPLAY_FIGSIZE
) -> None:
    """
    Crea y guarda una imagen global con todas las subimágenes y sus títulos.
    """
    plt.rcParams["font.family"] = FONT_FAMILY

    n = len(images)
    cols = 3
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.array(axes).reshape(-1)

    for ax, img, title in zip(axes, images, titles):
        img_to_show = image_for_display(img)

        if img_to_show.ndim == 2:
            ax.imshow(img_to_show, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img_to_show)

        ax.set_title(
            title,
            fontsize=FONT_SIZE,
            fontname=FONT_FAMILY,
            pad=TITLE_PAD
        )
        ax.axis("off")

    for ax in axes[len(images):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# LÓGICA PRINCIPAL
# ============================================================

def build_augmentation_sets(image_array: np.ndarray) -> Tuple[List[np.ndarray], List[str]]:
    """
    Construye la colección de imágenes a mostrar:
    - original
    - cada parámetro por separado
    - combinadas
    """
    all_images: List[np.ndarray] = []
    all_titles: List[str] = []

    # Imagen original
    all_images.append(image_array)
    all_titles.append("Original")

    # Cada parámetro por separado
    individual_params = {
        "Rotación": {
            "rotation_range": AUGMENTATION_CONFIG["rotation_range"],
            "fill_mode": "constant",
            "cval": 0
        },
        "Desplazamiento vertical": {
            "width_shift_range": AUGMENTATION_CONFIG["width_shift_range"],
            "fill_mode": "constant",
            "cval": 0
        },
        "Desplazamiento horizontal": {
            "height_shift_range": AUGMENTATION_CONFIG["height_shift_range"],
            "fill_mode": "constant",
            "cval": 0
        },
        "Zoom": {
            "zoom_range": AUGMENTATION_CONFIG["zoom_range"],
            "fill_mode": "constant",
            "cval": 0
        },
        "Shear": {
            "shear_range": AUGMENTATION_CONFIG["shear_range"],
            "fill_mode": "constant",
            "cval": 0
        },
    }

    for param_name, param_dict in individual_params.items():
        datagen = ImageDataGenerator(**param_dict)
        examples = generate_examples(image_array, datagen, EXAMPLES_PER_PARAM)

        for i, img in enumerate(examples, start=1):
            all_images.append(img)
            all_titles.append(f"{param_name} {i}")

    # Todas las transformaciones combinadas
    datagen_combined = ImageDataGenerator(**AUGMENTATION_CONFIG)
    combined_examples = generate_examples(image_array, datagen_combined, COMBINED_EXAMPLES)

    for i, img in enumerate(combined_examples, start=1):
        all_images.append(img)
        all_titles.append(f"Combinada {i}")

    return all_images, all_titles


def main(
    image_path: str,
    output_dir: str = "salida_aumentos",
    resize: Tuple[int, int] | None = None
) -> None:
    ensure_output_dir(output_dir)

    # Cargar imagen
    image_array = load_image(image_path, target_size=resize)

    # Generar conjunto de ejemplos
    images, titles = build_augmentation_sets(image_array)

    # Guardar imágenes individuales
    save_individual_images(images, titles, output_dir)

    # Guardar mosaico global
    global_output_path = os.path.join(output_dir, "resumen_aumentos.png")
    create_global_figure(images, titles, global_output_path)

    print("Proceso completado.")
    print(f"Imagen global guardada en: {global_output_path}")
    print(f"Imágenes individuales guardadas en: {output_dir}")


if __name__ == "__main__":
    main(
        "../../BaseDatos/ECGData_ImgSuavizadas_299_299_EscalaGrises/00001_02.png"
    )