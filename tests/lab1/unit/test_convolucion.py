"""Pruebas unitarias para el modulo de convolucion lineal."""

import numpy as np
import pytest

from psi_lab.lab1.convolucion import convolucion_directa, convolucion_fft


@pytest.mark.parametrize("n_x, n_h", [(50, 15), (15, 50), (1, 10), (128, 128)])
def test_convolucion_coincide_con_numpy(n_x, n_h):
    """Verifica largo N + M - 1 y coincidencia con np.convolve en modo full."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal(n_x)
    h = rng.standard_normal(n_h)

    esperado = np.convolve(x, h, mode="full")
    y_dir = convolucion_directa(x, h)
    y_fft = convolucion_fft(x, h)

    assert y_dir.shape == (n_x + n_h - 1,)
    assert y_fft.shape == (n_x + n_h - 1,)
    assert np.allclose(y_dir, esperado, atol=1e-12)
    assert np.allclose(y_fft, esperado, atol=1e-12)


def test_propiedad_conmutativa():
    """Comprueba que x * h == h * x tanto en directa como en FFT."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal(40)
    h = rng.standard_normal(17)

    assert np.allclose(convolucion_directa(x, h), convolucion_directa(h, x))
    assert np.allclose(convolucion_fft(x, h), convolucion_fft(h, x))


def test_identidad_y_desplazamiento_impulso():
    """Convolucionar con delta[n - n0] debe desplazar la senal n0 muestras."""
    x = np.array([1.0, -2.5, 3.0, 4.5, -1.0])
    n0 = 4
    delta = np.zeros(8)
    delta[n0] = 1.0

    y_dir = convolucion_directa(x, delta)
    y_fft = convolucion_fft(x, delta)

    assert np.allclose(y_dir[n0 : n0 + x.size], x)
    assert np.allclose(y_fft[n0 : n0 + x.size], x)
    assert np.allclose(y_dir[:n0], 0.0)


def test_convolucion_senales_complejas():
    """Valida el soporte para arreglos complejos en ambas funciones."""
    rng = np.random.default_rng(99)
    x = rng.standard_normal(30) + 1j * rng.standard_normal(30)
    h = rng.standard_normal(12) + 1j * rng.standard_normal(12)

    esperado = np.convolve(x, h, mode="full")
    assert np.allclose(convolucion_directa(x, h), esperado)
    assert np.allclose(convolucion_fft(x, h), esperado)