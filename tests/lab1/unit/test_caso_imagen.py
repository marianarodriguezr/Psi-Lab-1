#Aquí se probará cada parte desarrollada en caso_imagen.py, usando datos sintéticos para el CI. 

import csv

import numpy as np
import pytest
from scipy.ndimage import convolve

"""Pruebas unitarias para convolucion 2D separable y metricas de imagen."""

from psi_lab.lab1.caso_c_imagen import (
    agregar_ruido_periodico,
    aplicar_mascara_notch,
    convolucion_2d_separable,
    detectar_picos_periodicos,
    dft2,
    evaluar_restauracion,
    idft2,
    intercambiar_fase,
    mascara_notch_gaussiana,
    mascara_notch_ideal,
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

def test_convolucion_2d_coincide_con_referencia_espacial():
    """Verifica que la convolucion separable por FFT coincide con la 2D exacta."""
    rng = np.random.default_rng(7)
    im = rng.uniform(0.0, 1.0, size=(24, 30))
    k1d = nucleo_gaussiano_1d(sigma=1.2)
    kernel_2d = np.outer(k1d, k1d)

    esperado = convolve(im, kernel_2d, mode="nearest")
    obtenido = convolucion_2d_separable(im, k1d)

    assert np.allclose(obtenido, esperado, atol=1e-11)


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


def test_ruido_periodico_horizontal_valores_conocidos():
    imagen = np.full((3, 4), 0.5)
    original = imagen.copy()

    salida = agregar_ruido_periodico(imagen, 0.2, 1, 0)

    esperado = np.tile([0.7, 0.5, 0.3, 0.5], (3, 1))
    assert np.allclose(salida, esperado, atol=1e-15)
    assert np.array_equal(imagen, original)
    assert not np.shares_memory(salida, imagen)


def test_ruido_periodico_diagonal_valores_conocidos():
    esperado = np.array([[1, 0, -1, 0], [0, -1, 0, 1], [-1, 0, 1, 0], [0, 1, 0, -1]])
    salida = agregar_ruido_periodico(np.zeros((4, 4)), 1, 1, 1)
    assert np.allclose(salida, esperado, atol=1e-14)


@pytest.mark.parametrize("amplitud", [0, 0.3])
def test_ruido_periodico_frecuencia_cero(amplitud):
    imagen = np.arange(12).reshape(3, 4)
    assert np.allclose(agregar_ruido_periodico(imagen, amplitud, 0, 0), imagen + amplitud)


def test_ruido_periodico_amplitud_cero_conserva_imagen():
    imagen = np.arange(20, dtype=np.uint8).reshape(4, 5)
    salida = agregar_ruido_periodico(imagen, 0, 1.5, -2.25)
    assert np.array_equal(salida, imagen)
    assert np.issubdtype(salida.dtype, np.floating)


def test_ruido_periodico_no_recorta_ni_desborda_enteros():
    imagen = np.full((2, 4), 250, dtype=np.uint8)
    salida = agregar_ruido_periodico(imagen, 300, 1, 0)
    assert np.allclose(salida[0], [550, 250, -50, 250])
    assert np.all(imagen == 250)


@pytest.mark.parametrize(
    "forma, u0, v0",
    [((24, 40), 5, 3), ((31, 45), 7, -4), ((24, 40), 5, 0), ((24, 40), 0, 3)],
)
def test_ruido_periodico_produce_dos_picos_simetricos(forma, u0, v0):
    amplitud = 0.2
    imagen = np.zeros(forma)
    ruido = agregar_ruido_periodico(imagen, amplitud, u0, v0)
    espectro = np.fft.fftshift(np.fft.fft2(ruido))

    # Un coseno es la suma de dos exponenciales: cada pico vale A*alto*ancho/2.
    alto, ancho = forma
    esperado = np.zeros(forma, dtype=complex)
    esperado[(alto // 2 + v0) % alto, (ancho // 2 + u0) % ancho] = amplitud * alto * ancho / 2
    esperado[(alto // 2 - v0) % alto, (ancho // 2 - u0) % ancho] = amplitud * alto * ancho / 2
    assert np.allclose(espectro, esperado, atol=1e-10, rtol=1e-12)


def test_ruido_periodico_admite_frecuencias_fraccionarias():
    salida = agregar_ruido_periodico(np.zeros((3, 5)), 0.2, 1.5, -0.75)
    esperado = np.array([
        [0.2 * np.cos(2 * np.pi * (1.5 * x / 5 - 0.75 * y / 3)) for x in range(5)]
        for y in range(3)
    ])
    assert np.allclose(salida, esperado, atol=1e-14)


@pytest.mark.parametrize("imagen", [[], np.empty((0, 4)), [1, 2], np.zeros((2, 2, 3)), [[np.nan]], [[np.inf]], [[1j]], [["a"]], [[True]]])
def test_ruido_periodico_rechaza_imagen_invalida(imagen):
    with pytest.raises(ValueError, match="imagen"):
        agregar_ruido_periodico(imagen, 0.2, 1, 1)


@pytest.mark.parametrize("amplitud", [-1, np.nan, np.inf, True, "0.2", 1j])
def test_ruido_periodico_rechaza_amplitud_invalida(amplitud):
    with pytest.raises(ValueError, match="amplitud"):
        agregar_ruido_periodico(np.zeros((4, 4)), amplitud, 1, 1)


@pytest.mark.parametrize("parametro", ["u0", "v0"])
@pytest.mark.parametrize("valor", [np.nan, np.inf, True, "1", 1j])
def test_ruido_periodico_rechaza_frecuencia_invalida(parametro, valor):
    frecuencias = {"u0": 1, "v0": 1}
    frecuencias[parametro] = valor
    with pytest.raises(ValueError, match=parametro):
        agregar_ruido_periodico(np.zeros((4, 4)), 0.2, **frecuencias)


@pytest.mark.parametrize("forma, u0, v0", [((64, 80), 12, 9), ((63, 79), 13, -8), ((64, 80), 12, 0), ((63, 79), 0, 11), ((31, 45), 22, 15)])
def test_detector_ubica_par_conjugado(forma, u0, v0):
    imagen = agregar_ruido_periodico(np.full(forma, 0.5), 0.2, u0, v0)
    original = imagen.copy()
    pares = detectar_picos_periodicos(imagen)
    alto, ancho = forma
    esperado = {
        ((alto // 2 + v0) % alto, (ancho // 2 + u0) % ancho),
        ((alto // 2 - v0) % alto, (ancho // 2 - u0) % ancho),
    }
    assert pares.shape == (1, 2, 2)
    assert {tuple(pico) for pico in pares[0]} == esperado
    assert np.array_equal(imagen, original)


def test_detector_dos_interferencias_sobre_fondo_aleatorio():
    rng = np.random.default_rng(2026)
    imagen = rng.normal(0.5, 0.01, (64, 80))
    imagen = agregar_ruido_periodico(imagen, 0.2, 12, 9)
    imagen = agregar_ruido_periodico(imagen, 0.1, 25, -15)

    pares = detectar_picos_periodicos(imagen, n_pares=2)

    esperado = {frozenset({(41, 52), (23, 28)}), frozenset({(17, 65), (47, 15)})}
    assert pares.shape == (2, 2, 2)
    assert {frozenset(tuple(pico) for pico in par) for par in pares} == esperado


@pytest.mark.parametrize("valor", [0, 0.5])
def test_detector_imagen_constante_sin_picos(valor):
    pares = detectar_picos_periodicos(np.full((32, 40), valor))
    assert pares.shape == (0, 2, 2)
    assert np.issubdtype(pares.dtype, np.integer)


def test_detector_excluye_zona_dc():
    imagen = agregar_ruido_periodico(np.zeros((32, 40)), 1, 2, 1)
    assert detectar_picos_periodicos(imagen, radio_dc=5).shape == (0, 2, 2)
    assert detectar_picos_periodicos(imagen, radio_dc=0).shape == (1, 2, 2)


def test_detector_devuelve_solo_pares_disponibles():
    imagen = agregar_ruido_periodico(np.zeros((64, 80)), 0.2, 12, 9)
    assert detectar_picos_periodicos(imagen, n_pares=3).shape == (1, 2, 2)
    assert detectar_picos_periodicos(imagen, umbral_db=300).shape == (0, 2, 2)


def test_detector_ignora_nyquist_conjugado_consigo_mismo():
    imagen = agregar_ruido_periodico(np.zeros((32, 40)), 1, 20, 0)
    assert detectar_picos_periodicos(imagen).shape == (0, 2, 2)


@pytest.mark.parametrize("imagen", [[], [1, 2], [[np.nan]], [[np.inf]], [[1j]], [["a"]]])
def test_detector_rechaza_imagen_invalida(imagen):
    with pytest.raises(ValueError, match="imagen"):
        detectar_picos_periodicos(imagen)


@pytest.mark.parametrize("nombre, valor", [("n_pares", 0), ("n_pares", 1.5), ("n_pares", True), ("radio_dc", -1), ("radio_dc", np.inf), ("separacion", 0), ("separacion", 1.5), ("umbral_db", -1), ("umbral_db", np.nan)])
def test_detector_rechaza_parametro_invalido(nombre, valor):
    with pytest.raises(ValueError, match=nombre):
        detectar_picos_periodicos(np.zeros((32, 40)), **{nombre: valor})


def test_notch_ideal_discos_de_radio_uno():
    pares = np.array([[[3, 3], [7, 9]]])
    mascara = mascara_notch_ideal((11, 13), pares, radio=1)
    ceros = set()
    for cy, cx in pares[0]:
        ceros.update({(cy, cx), (cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)})
    assert set(map(tuple, np.argwhere(mascara == 0))) == ceros
    assert set(np.unique(mascara)) == {0, 1}
    assert mascara[5, 6] == 1


@pytest.mark.parametrize("forma, pares", [((32, 40), [[[8, 12], [24, 28]]]), ((31, 45), [[[0, 0], [30, 44]]])])
def test_notch_ideal_simetria_conjugada_y_bordes(forma, pares):
    mascara = mascara_notch_ideal(forma, pares, radio=2)
    # En coordenadas FFT sin centrar, el conjugado de (i,j) es (-i,-j) modulo N.
    sin_centrar = np.fft.ifftshift(mascara)
    iy = (-np.arange(forma[0])) % forma[0]
    ix = (-np.arange(forma[1])) % forma[1]
    assert np.array_equal(sin_centrar, sin_centrar[np.ix_(iy, ix)])
    assert mascara.shape == forma
    assert mascara[forma[0] // 2, forma[1] // 2] == 1
    if forma == (31, 45):
        assert mascara[0, -1] == 0
        assert mascara[-1, 0] == 0


@pytest.mark.parametrize("pares", [[], np.empty((0, 2, 2), dtype=int)])
def test_notch_ideal_sin_pares_es_identidad(pares):
    assert np.array_equal(mascara_notch_ideal((17, 23), pares), np.ones((17, 23)))


def test_notch_ideal_radio_cero_y_pares_repetidos():
    par = [[[3, 3], [7, 9]]]
    mascara = mascara_notch_ideal((11, 13), par, radio=0)
    assert np.count_nonzero(mascara == 0) == 2
    assert np.array_equal(mascara, mascara_notch_ideal((11, 13), par + par, radio=0))


@pytest.mark.parametrize("forma", [(64, 80), (63, 79)])
def test_notch_ideal_elimina_coseno_y_conserva_senal(forma):
    # Se conserva una componente de baja frecuencia distinta de la interferencia.
    limpia = agregar_ruido_periodico(np.full(forma, 0.5), 0.1, 2, 1)
    contaminada = agregar_ruido_periodico(limpia, 0.2, 12, 9)
    pares = detectar_picos_periodicos(contaminada)
    mascara = mascara_notch_ideal(forma, pares, radio=2)
    espectro = np.fft.fftshift(np.fft.fft2(contaminada))
    restaurada = np.fft.ifft2(np.fft.ifftshift(espectro * mascara))

    assert pares.shape == (1, 2, 2)
    assert np.max(np.abs(restaurada.imag)) < 1e-12
    assert np.allclose(restaurada.real, limpia, atol=1e-12)
    assert np.mean(restaurada.real) == pytest.approx(np.mean(limpia))


@pytest.mark.parametrize("forma", [(0, 4), (-1, 4), (4,), (4, 5, 6), (4.0, 5), (True, True)])
def test_notch_ideal_rechaza_forma_invalida(forma):
    with pytest.raises(ValueError, match="forma"):
        mascara_notch_ideal(forma, [])


@pytest.mark.parametrize("radio", [-1, np.inf, np.nan, True, "2"])
def test_notch_ideal_rechaza_radio_invalido(radio):
    with pytest.raises(ValueError, match="radio"):
        mascara_notch_ideal((16, 20), [], radio)


@pytest.mark.parametrize("pares", [[[1, 2]], [[[1, 2], [3, 4]]], [[[1.0, 2.0], [15.0, 18.0]]], [[[-1, 2], [1, 18]]], [[[16, 2], [0, 18]]], [[[1, 20], [15, 0]]]])
def test_notch_ideal_rechaza_pares_invalidos(pares):
    with pytest.raises(ValueError, match="pares"):
        mascara_notch_ideal((16, 20), pares)


def test_notch_gaussiana_valores_segun_formula():
    pares = [[[8, 12], [24, 28]]]
    mascara = mascara_notch_gaussiana((32, 40), pares, sigma=2)
    # En (8,14), las distancias periodicas al cuadrado son 4 y 16²+14².
    esperado = (1 - np.exp(-4 / 8)) * (1 - np.exp(-(16**2 + 14**2) / 8))
    assert mascara[8, 14] == pytest.approx(esperado)
    assert mascara[8, 12] == 0
    assert mascara[24, 28] == 0
    assert np.all(np.isfinite(mascara))
    assert np.all((mascara >= 0) & (mascara <= 1))
    assert np.any((mascara > 0) & (mascara < 1))


@pytest.mark.parametrize("forma, pares", [((32, 40), [[[8, 12], [24, 28]]]), ((31, 45), [[[0, 0], [30, 44]]])])
def test_notch_gaussiana_simetria_conjugada(forma, pares):
    mascara = mascara_notch_gaussiana(forma, pares, sigma=2)
    sin_centrar = np.fft.ifftshift(mascara)
    iy = (-np.arange(forma[0])) % forma[0]
    ix = (-np.arange(forma[1])) % forma[1]
    assert np.allclose(sin_centrar, sin_centrar[np.ix_(iy, ix)], atol=1e-15)


@pytest.mark.parametrize("pares", [[], np.empty((0, 2, 2), dtype=int)])
def test_notch_gaussiana_sin_pares_es_identidad(pares):
    assert np.array_equal(mascara_notch_gaussiana((17, 23), pares), np.ones((17, 23)))


def test_notch_gaussiana_sigma_mayor_ensancha_rechazo():
    pares = [[[8, 12], [24, 28]]]
    estrecha = mascara_notch_gaussiana((32, 40), pares, sigma=1)
    ancha = mascara_notch_gaussiana((32, 40), pares, sigma=4)
    assert np.all(ancha <= estrecha)
    assert ancha[8, 14] < estrecha[8, 14]
    # El ancho tambien puede afectar a la continua: no se fuerza su ganancia a uno.
    assert ancha[16, 20] < estrecha[16, 20]


def test_notch_gaussiana_pares_repetidos_no_cambian_mascara():
    par = [[[8, 12], [24, 28]]]
    assert np.array_equal(
        mascara_notch_gaussiana((32, 40), par),
        mascara_notch_gaussiana((32, 40), par + par),
    )


@pytest.mark.parametrize("sigma", [1e-200, 1e200])
def test_notch_gaussiana_sigma_extremo_finito(sigma):
    with np.errstate(all="raise"):
        mascara = mascara_notch_gaussiana((32, 40), [[[8, 12], [24, 28]]], sigma=sigma)
    assert np.all(np.isfinite(mascara))
    assert np.all((mascara >= 0) & (mascara <= 1))


@pytest.mark.parametrize("forma", [(64, 80), (63, 79)])
def test_notch_gaussiana_elimina_coseno_y_conserva_senal_lejana(forma):
    limpia = agregar_ruido_periodico(np.full(forma, 0.5), 0.1, 2, 1)
    contaminada = agregar_ruido_periodico(limpia, 0.2, 12, 9)
    pares = detectar_picos_periodicos(contaminada)
    mascara = mascara_notch_gaussiana(forma, pares, sigma=1)
    espectro = np.fft.fftshift(np.fft.fft2(contaminada))
    restaurada = np.fft.ifft2(np.fft.ifftshift(espectro * mascara))
    assert pares.shape == (1, 2, 2)
    assert np.max(np.abs(restaurada.imag)) < 1e-12
    assert np.allclose(restaurada.real, limpia, atol=1e-12)


@pytest.mark.parametrize("forma", [(0, 4), (-1, 4), (4,), (4.0, 5)])
def test_notch_gaussiana_rechaza_forma_invalida(forma):
    with pytest.raises(ValueError, match="forma"):
        mascara_notch_gaussiana(forma, [])


@pytest.mark.parametrize("sigma", [0, -1, np.inf, np.nan, True, "2"])
def test_notch_gaussiana_rechaza_sigma_invalido(sigma):
    with pytest.raises(ValueError, match="sigma"):
        mascara_notch_gaussiana((16, 20), [], sigma)


@pytest.mark.parametrize("pares", [[[1, 2]], [[[1, 2], [3, 4]]], [[[1.0, 2.0], [15.0, 18.0]]], [[[-1, 2], [1, 18]]]])
def test_notch_gaussiana_rechaza_pares_invalidos(pares):
    with pytest.raises(ValueError, match="pares"):
        mascara_notch_gaussiana((16, 20), pares)


@pytest.mark.parametrize("forma", [(1, 1), (32, 40), (31, 45)])
def test_aplicar_notch_mascara_identidad(forma):
    imagen = np.random.default_rng(2026).normal(size=forma)
    mascara = np.ones(forma, dtype=bool)
    original_imagen, original_mascara = imagen.copy(), mascara.copy()
    salida = aplicar_mascara_notch(imagen, mascara)
    assert salida.shape == imagen.shape
    assert np.isrealobj(salida)
    assert np.allclose(salida, imagen, atol=1e-12)
    assert np.array_equal(imagen, original_imagen)
    assert np.array_equal(mascara, original_mascara)
    assert not np.shares_memory(salida, imagen)


@pytest.mark.parametrize("ganancia", [0, 0.3, 1])
def test_aplicar_notch_ganancia_uniforme(ganancia):
    imagen = np.arange(120, dtype=np.uint8).reshape(10, 12)
    salida = aplicar_mascara_notch(imagen, np.full(imagen.shape, ganancia))
    assert np.allclose(salida, imagen * ganancia, atol=1e-12)
    assert np.issubdtype(salida.dtype, np.floating)


@pytest.mark.parametrize("forma", [(64, 80), (63, 79)])
@pytest.mark.parametrize("tipo", ["ideal", "gaussiana"])
def test_aplicar_notch_restaura_dos_interferencias(forma, tipo):
    limpia = agregar_ruido_periodico(np.full(forma, 0.5), 0.1, 2, 1)
    contaminada = agregar_ruido_periodico(limpia, 0.2, 12, 9)
    contaminada = agregar_ruido_periodico(contaminada, 0.1, 25, -15)
    pares = detectar_picos_periodicos(contaminada, n_pares=2)
    if tipo == "ideal":
        mascara = mascara_notch_ideal(forma, pares, radio=2)
    else:
        mascara = mascara_notch_gaussiana(forma, pares, sigma=1)
    salida = aplicar_mascara_notch(contaminada, mascara)

    assert pares.shape == (2, 2, 2)
    assert np.allclose(salida, limpia, atol=1e-12)
    # La salida real mantiene el espectro esperado: no se oculta una asimetria.
    esperado = np.fft.fftshift(np.fft.fft2(contaminada)) * mascara
    assert np.allclose(np.fft.fftshift(np.fft.fft2(salida)), esperado, atol=1e-10)


def test_aplicar_notch_no_recorta_intensidades():
    # Una señal con intensidades negativas o mayores que uno debe conservarlas.
    imagen = np.array([[-0.5, 1.5], [2.0, -1.0]])
    assert np.allclose(aplicar_mascara_notch(imagen, np.ones((2, 2))), imagen)


@pytest.mark.parametrize("imagen", [[], [1, 2], [[np.nan]], [[np.inf]], [[1j]], [["a"]]])
def test_aplicar_notch_rechaza_imagen_invalida(imagen):
    with pytest.raises(ValueError, match="imagen"):
        aplicar_mascara_notch(imagen, np.ones((2, 2)))


@pytest.mark.parametrize("mascara", [np.ones((3, 3)), np.full((4, 4), np.nan), np.full((4, 4), np.inf), np.full((4, 4), -0.1), np.full((4, 4), 1.1), np.ones((4, 4), dtype=complex), np.full((4, 4), "a")])
def test_aplicar_notch_rechaza_mascara_invalida(mascara):
    with pytest.raises(ValueError, match="mascara"):
        aplicar_mascara_notch(np.ones((4, 4)), mascara)


@pytest.mark.parametrize("forma", [(8, 10), (9, 11)])
def test_aplicar_notch_rechaza_mascara_asimetrica(forma):
    mascara = np.ones(forma)
    mascara[1, 2] = 0
    with pytest.raises(ValueError, match="simetria"):
        aplicar_mascara_notch(np.zeros(forma), mascara)


def test_experimento_caso_combina_dft_y_notch_con_datos_sinteticos(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    from psi_lab.lab1.experimentos import exp_caso

    # El CI usa una imagen sintetica y no carga fotografias ni descarga datos.
    imagen = np.random.default_rng(2026).integers(80, 160, size=(128, 160), dtype=np.uint8)
    monkeypatch.setattr(exp_caso.data, "camera", lambda: imagen.copy())
    monkeypatch.setattr(exp_caso.data, "astronaut", lambda: np.repeat(imagen[:, :, None], 3, axis=2))
    monkeypatch.setattr(
        exp_caso,
        "cargar_foto_moire",
        lambda: agregar_ruido_periodico(imagen.astype(np.float64) / 255.0, 0.2, 20, 15),
    )
    figuras_previas = plt.get_fignums()
    exp_caso.generar(tmp_path)
    destino = tmp_path / "caso_c_notch"
    assert plt.get_fignums() == figuras_previas
    for nombre in ["caso_c_magnitud_fase.png", "caso_c_intercambio_fase.png"]:
        assert (tmp_path / nombre).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    for nombre in ["comparacion_notch", "espectro_mascaras", "ringing"]:
        assert (destino / f"{nombre}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert (destino / f"{nombre}.pdf").read_bytes().startswith(b"%PDF-")
    assert (destino / "metodo.md").is_file()

    with (destino / "picos_detectados.csv").open(encoding="utf-8", newline="") as archivo:
        picos = list(csv.DictReader(archivo))
    assert {(int(p["u_bin"]), int(p["v_bin"])) for p in picos} == {(40, 25), (-40, -25)}
    with (destino / "metricas.csv").open(encoding="utf-8", newline="") as archivo:
        metricas = list(csv.DictReader(archivo))
    assert len(metricas) == 7
    assert metricas[0]["metodo"] == "contaminada"
    assert {(f["metodo"], int(f["ancho_bins"])) for f in metricas[1:]} == {
        (metodo, anchura) for metodo in ["ideal", "gaussiana"] for anchura in [1, 3, 5]
    }
    for fila in metricas[1:]:
        assert float(fila["psnr_db"]) > float(metricas[0]["psnr_db"])
        assert float(fila["ssim"]) > float(metricas[0]["ssim"])

    with (destino / "ringing.csv").open(encoding="utf-8", newline="") as archivo:
        ringing = {fila["metodo"]: fila for fila in csv.DictReader(archivo)}
    assert 0 <= float(ringing["gaussiana"]["energia_lejana"]) < float(ringing["ideal"]["energia_lejana"])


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


def test_deteccion_potencia_localiza_interferencia_extendida():
    # Una envolvente espacial distribuye el tono entre bins vecinos.
    alto, ancho = 256, 320
    y, x = np.mgrid[:alto, :ancho]
    envolvente = np.exp(-((x - ancho / 2)**2 + (y - alto / 2)**2) / (2 * 12**2))
    ruido = 0.4 * envolvente * np.cos(2 * np.pi * (60 * x / ancho + 40 * y / alto))
    aislado = 0.0001 * np.cos(2 * np.pi * (110 * x / ancho + 90 * y / alto))
    imagen = 0.5 + ruido + aislado
    anterior = detectar_picos_periodicos(imagen, radio_dc=20)
    pares = detectar_picos_periodicos(imagen, radio_dc=20, umbral_db=3, metodo="potencia")
    centro = np.array([alto // 2, ancho // 2])
    assert {tuple(p) for p in (anterior[0] - centro)} == {(-90, -110), (90, 110)}
    assert {tuple(p) for p in (pares[0] - centro)} == {(-40, -60), (40, 60)}
    restaurada = aplicar_mascara_notch(imagen, mascara_notch_gaussiana(imagen.shape, pares, 10))
    # Se mide error frente al fondo sintetico conocido, no solo cambio visual.
    assert np.mean((restaurada - 0.5)**2) < 0.02 * np.mean((imagen - 0.5)**2)


@pytest.mark.parametrize("forma", [(256, 320), (255, 319)])
def test_deteccion_potencia_conserva_pares_conjugados(forma):
    y, x = np.mgrid[:forma[0], :forma[1]]
    imagen = np.cos(2 * np.pi * (60 * x / forma[1] + 40 * y / forma[0]))
    pares = detectar_picos_periodicos(imagen, radio_dc=20, umbral_db=3, metodo="potencia")
    centro = np.array(forma) // 2
    assert pares.shape == (1, 2, 2)
    assert {tuple(p) for p in pares[0] - centro} == {(-40, -60), (40, 60)}


@pytest.mark.parametrize("imagen", [np.zeros((64, 80)), np.ones((64, 80))])
def test_deteccion_potencia_sin_interferencia(imagen):
    pares = detectar_picos_periodicos(imagen, umbral_db=3, metodo="potencia")
    assert pares.shape == (0, 2, 2)


def test_deteccion_rechaza_metodo_desconocido():
    with pytest.raises(ValueError, match="metodo"):
        detectar_picos_periodicos(np.ones((8, 8)), metodo="otro")


def test_caso_real_documenta_escalas_y_parametros_sin_red(tmp_path, monkeypatch):
    import json

    import matplotlib.pyplot as plt

    from psi_lab.lab1.experimentos import exp_caso

    imagen = agregar_ruido_periodico(np.full((160, 192), 0.5), 0.2, 65, 25)
    monkeypatch.setattr(exp_caso, "cargar_foto_moire", lambda: np.repeat(imagen[:, :, None], 3, axis=2))
    figuras_previas = plt.get_fignums()
    exp_caso._caso_real_moire(tmp_path)
    assert plt.get_fignums() == figuras_previas
    info = json.loads((tmp_path / "caso_c_real_moire.json").read_text())
    assert info["forma"] == [160, 192]
    assert info["deteccion"]["metodo"] == "potencia"
    assert info["n_pares_detectados"] >= 1
    assert info["sigma_bins"] == 20
    assert len(info["escala_gris_comun"]) == 2
    assert info["escala_gris_comun"][0] < info["escala_gris_comun"][1]
    assert info["recorte_filas"] == [0, 160]
    assert info["recorte_columnas"] == [0, 192]
    assert (tmp_path / "caso_c_real_moire.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "caso_c_real_moire.pdf").read_bytes().startswith(b"%PDF-")
