"""Convolucion lineal discreta: implementacion directa y mediante FFT."""

import numpy as np


def convolucion_directa(x, h):
    """Calcula la convolucion lineal completa de largo len(x) + len(h) - 1.

    Parametros
    ----------
    x : array_like
        Senal de entrada unidimensional de largo N.
    h : array_like
        Respuesta al impulso unidimensional de largo M.

    Retorna
    -------
    np.ndarray
        Resultado de la convolucion lineal de largo N + M - 1.
    """
    x_arr = np.asarray(x)
    h_arr = np.asarray(h)

    if x_arr.ndim != 1 or h_arr.ndim != 1:
        raise ValueError("Las senales x y h deben ser arreglos unidimensionales.")
    if x_arr.size == 0 or h_arr.size == 0:
        raise ValueError("Las senales x y h no pueden estar vacias.")

    n_x = x_arr.size
    n_h = h_arr.size
    dtype = np.result_type(x_arr, h_arr, np.float64)
    y = np.zeros(n_x + n_h - 1, dtype=dtype)

    for k in range(n_h):
        y[k : k + n_x] += h_arr[k] * x_arr

    return y


def convolucion_fft(x, h):
    """Calcula la convolucion lineal mediante el teorema de la convolucion y zero-padding.

    Parametros
    ----------
    x : array_like
        Senal de entrada unidimensional de largo N.
    h : array_like
        Respuesta al impulso unidimensional de largo M.

    Retorna
    -------
    np.ndarray
        Resultado de la convolucion lineal de largo N + M - 1.
    """
    x_arr = np.asarray(x)
    h_arr = np.asarray(h)

    if x_arr.ndim != 1 or h_arr.ndim != 1:
        raise ValueError("Las senales x y h deben ser arreglos unidimensionales.")
    if x_arr.size == 0 or h_arr.size == 0:
        raise ValueError("Las senales x y h no pueden estar vacias.")

    n_out = x_arr.size + h_arr.size - 1
    # Siguiente potencia de 2 >= n_out para maximizar eficiencia de la FFT
    n_fft = 1 << (n_out - 1).bit_length()

    if np.iscomplexobj(x_arr) or np.iscomplexobj(h_arr):
        spec_x = np.fft.fft(x_arr, n=n_fft)
        spec_h = np.fft.fft(h_arr, n=n_fft)
        y = np.fft.ifft(spec_x * spec_h)[:n_out]
    else:
        spec_x = np.fft.rfft(x_arr, n=n_fft)
        spec_h = np.fft.rfft(h_arr, n=n_fft)
        y = np.fft.irfft(spec_x * spec_h, n=n_fft)[:n_out]

    return y