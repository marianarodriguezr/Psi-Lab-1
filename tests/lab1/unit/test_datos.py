import numpy as np

from psi_lab.lab1.datos import cargar_astronaut, cargar_camera


def _revisar_img(imagen):
    assert imagen.ndim == 2 # Tiene dos dimensiones, o sea, es en grises
    assert imagen.shape == (512, 512) # Es de 512 x 512
    assert imagen.dtype == np.float64 # Es de tipo float
    assert imagen.min() >= 0 # Tiene valores entre 0
    assert imagen.max() <= 1 # ... y 1


def test_cargar_camera():
    img = cargar_camera()
    _revisar_img(img)


def test_cargar_astronaut():
    img = cargar_astronaut()
    _revisar_img(img)