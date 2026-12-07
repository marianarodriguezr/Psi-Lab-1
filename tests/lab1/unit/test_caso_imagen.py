#Aquí se probará cada parte desarrollada en caso_imagen.py, usando datos sintéticos para el CI. 

import numpy as np
import pytest

"""Pruebas unitarias para convolucion 2D separable y metricas de imagen."""

from psi_lab.lab1.caso_c_imagen import (
    convolucion_2d_separable,
    dft2,
    evaluar_restauracion,
    idft2,
    intercambiar_fase,
    nucleo_gaussiano_1d,
    psnr,
)
from psi_lab.lab1.dft import dft, idft


def test_nucleo_gaussiano_normalizado_y_simetrico():
    """El kernel gaussiano 1D debe sumar 1 y ser simetrico."""
    k = nucleo_gaussiano_1d(sigma=1.5)
    assert k.ndim == 1
    assert k.size % 2 == 1
    assert np.sum(k) == pytest.approx(1.0)
    assert np.allclose(k, k[::-1])


def test_convolucion_2d_preserva_imagen_constante():
    """Al filtrar una imagen constante con kernel normalizado, no cambia."""
    im = np.full((32, 40), 0.75)
    k = nucleo_gaussiano_1d(sigma=2.0)
    salida = convolucion_2d_separable(im, k)

    assert salida.shape == im.shape
    assert np.allclose(salida, im, atol=1e-12)


def test_convolucion_2d_atenua_ruido():
    """El suavizado gaussiano debe reducir la varianza de ruido aleatorio."""
    rng = np.random.default_rng(10)
    ruido = rng.normal(0.5, 0.1, size=(64, 64))
    k = nucleo_gaussiano_1d(sigma=2.0)
    filtrada = convolucion_2d_separable(ruido, k)

    assert np.var(filtrada) < np.var(ruido)


def test_psnr_y_ssim_propiedades():
    """Valida PSNR infinito en imagenes identicas y valor teorico conocido."""
    im = np.linspace(0.0, 1.0, 64 * 64).reshape(64, 64)
    assert np.isinf(psnr(im, im, max_val=1.0))

    # Error uniforme de 0.1 => MSE = 0.01 => PSNR = 10 * log10(1 / 0.01) = 20 dB
    im_desplazada = im + 0.1
    assert psnr(im, im_desplazada, max_val=1.0) == pytest.approx(20.0, rel=1e-12)

    metricas = evaluar_restauracion(im, im, max_val=1.0)
    assert np.isinf(metricas["psnr_db"])
    assert metricas["ssim"] == pytest.approx(1.0)


def test_dft2_coincide_con_fft2():
    M = np.random.default_rng(0).standard_normal((4, 6))
    assert np.allclose(dft2(M, dft1=dft), np.fft.fft2(M))


def test_idft2_coincide_con_ifft2():
    m = np.random.default_rng(0).standard_normal((4, 6))
    assert np.allclose(idft2(m, idft1=idft), np.fft.ifft2(m))
    assert np.allclose(idft2(dft2(m, dft1=dft), idft1=idft), m)


def test_intercambiar_fase():

    # Se crean matrices distintas 8x8
    rng = np.random.default_rng(0)
    a = rng.standard_normal((8, 8))
    b = rng.standard_normal((8, 8))

    # Se realizan dos comprobaciones
    # Que de el mismo resultado
    assert np.allclose(intercambiar_fase(a, a), a)

    # El resultado debe conservar la magnitud de la primera imagen
    r = intercambiar_fase(a, b)
    assert np.allclose(np.abs(dft2(r)), np.abs(dft2(a)))