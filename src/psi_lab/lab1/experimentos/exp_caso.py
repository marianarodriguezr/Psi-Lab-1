"""Experimentos del caso aplicado C: imagenes"""

import os

import matplotlib.pyplot as plt
import numpy as np
from skimage import data, img_as_float
from skimage.color import rgb2gray

from psi_lab.lab1.caso_c_imagen import dft2, intercambiar_fase


def _magnitud_y_fase(out_dir):
    """Muestra la imagen camera, la magnitud (log) y la fase de su DFT 2D."""
    img = img_as_float(data.camera())
    img_dft2 = dft2(img)
    np.fft.fftshift(img_dft2)

    # Se crea la figura
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))

    # Panel 0: original
    ax[0].imshow(img, cmap="gray")
    ax[0].set_title("Original")
    ax[0].axis("off")

    # Panel 1: la magnitud de log
    ax[1].imshow(np.log1p(np.abs(img_dft2)), cmap="gray")
    ax[1].set_title("Magnitud (log)")
    ax[1].axis("off")

    # Panel 2: la fase
    ax[2].imshow(np.angle(img_dft2), cmap="gray")
    ax[2].set_title("La fase")
    ax[2].axis("off")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "caso_c_magnitud_fase.png"))
    plt.close(fig)


def _intercambio_fase(out_dir):
    a = img_as_float(data.camera())
    b = rgb2gray(data.astronaut())

    mezcla1 = intercambiar_fase(a, b) # Magnitud de a fase de b
    mezcla2 = intercambiar_fase(b, a) # Magnitud de b fase de a

    fig, ax = plt.subplots(2, 2, figsize=(10, 10)) # Se crean las figuras 2x2

    # Panel 0: Camera original
    ax[0, 0].imshow(a, cmap="gray")
    ax[0, 0].set_title("Camera original")
    ax[0, 0].axis("off")

    # Panel 1: Astronaut original
    ax[0, 1].imshow(b, cmap="gray")
    ax[0, 1].set_title("Astronaut original")
    ax[0, 1].axis("off")

    # Panel 2: Magnitud de camera + fase de astronaut
    ax[1, 0].imshow(mezcla1, cmap="gray")
    ax[1, 0].set_title("Magnitud de camera + fase de astronaut")
    ax[1, 0].axis("off")

    # Panel 3: Magnitud de astronaut + fase de camera
    ax[1, 1].imshow(mezcla2, cmap="gray")
    ax[1, 1].set_title("Magnitud de astronaut + fase de camera")
    ax[1, 1].axis("off")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "caso_c_intercambio_fase.png"))
    plt.close(fig)
    



# out_dir carpeta donde se van a guardar las figuras
# Esta es la misma funcion para todos los exp
def generar(out_dir="out"):
    """Generar las figuras y tablas de esta seccion en out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    _magnitud_y_fase(out_dir)
    _intercambio_fase(out_dir)


# Ejecuta el archivo solo
if __name__ == "__main__":
    generar() #Utiliza la carpeta out