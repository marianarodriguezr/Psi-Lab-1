import numpy as np
from skimage import io

from psi_lab.lab1.datos import (
    NOMBRE_MOIRE,
    URL_MOIRE,
    cargar_astronaut,
    cargar_camera,
    cargar_foto_moire,
)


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


def test_foto_moire_descarga_nueva_y_reutiliza_cache(tmp_path, monkeypatch):
    from psi_lab.lab1 import datos

    # Una cache del perro no debe impedir la descarga de la foto nueva.
    io.imsave(tmp_path / "imagen_moire.png", np.zeros((16, 24), dtype=np.uint8), check_contrast=False)
    llamadas = []

    def descargar(url, ruta):
        llamadas.append((url, ruta))
        io.imsave(ruta, np.full((16, 24), 120, dtype=np.uint8), check_contrast=False)

    monkeypatch.setattr(datos.urllib.request, "urlretrieve", descargar)
    primera = cargar_foto_moire(tmp_path)
    segunda = cargar_foto_moire(tmp_path)
    assert llamadas == [(URL_MOIRE, str(tmp_path / NOMBRE_MOIRE))]
    assert primera.shape == (16, 24)
    assert primera.dtype == np.float64
    np.testing.assert_allclose(primera, 120 / 255)
    np.testing.assert_array_equal(primera, segunda)


def test_foto_moire_rgb_conserva_resolucion_sin_red(tmp_path, monkeypatch):
    from psi_lab.lab1 import datos

    imagen = np.random.default_rng(2026).integers(0, 256, (24, 40, 3), dtype=np.uint8)
    ruta = tmp_path / NOMBRE_MOIRE
    io.imsave(ruta, imagen)

    def descarga_prohibida(*args):
        raise AssertionError("No debe descargar si la foto nueva ya esta en cache")

    monkeypatch.setattr(datos.urllib.request, "urlretrieve", descarga_prohibida)
    cargada = cargar_foto_moire(tmp_path)
    assert cargada.shape == imagen.shape
    np.testing.assert_allclose(cargada, io.imread(ruta).astype(float) / 255, rtol=0, atol=1e-15)
