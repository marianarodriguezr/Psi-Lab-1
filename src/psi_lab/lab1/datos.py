"""Carga y generacion de datos para el caso aplicado C (imagenes).
Los datos no se versionan en git: se cargan desde skimage.data o se generan.
"""
import os
import urllib.request

from skimage import data, img_as_float, io
from skimage.color import rgb2gray

URL_MOIRE = "https://github.com/marianarodriguezr/Psi-Lab-1/releases/download/datos-v1/imagen_moire.png"

def cargar_camera():
    """Imagen 'camera' de skimage.data en escala de grises, float en [0, 1], 512 x 512."""
    return img_as_float(data.camera())


def cargar_astronaut():
    """Imagen 'astronaut' de skimage.data en escala de grises, float en [0, 1], 512 x 512."""
    return rgb2gray(data.astronaut())


def cargar_foto_moire(carpeta="data"):
    """Foto real con patron moire, en grises, cuadrada 1024 x 1024"""
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, "imagen_moire.png")

    if not os.path.exists(ruta):
        urllib.request.urlretrieve(URL_MOIRE, ruta)

    return img_as_float(io.imread(ruta))