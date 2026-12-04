"""Carga y generacion de datos para el caso aplicado C (imagenes).
Los datos no se versionan en git: se cargan desde skimage.data o se generan.
"""

import numpy as np
from skimage import data, img_as_float
from skimage.color import rgb2gray


def cargar_camera():
    """Imagen 'camera' de skimage.data en escala de grises, float en [0, 1], 512 x 512."""
    return img_as_float(data.camera())


def cargar_astronaut():
    """Imagen 'astronaut' de skimage.data en escala de grises, float en [0, 1], 512 x 512."""
    return rgb2gray(data.astronaut())