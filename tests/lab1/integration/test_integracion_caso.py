"""Pruebas de integracion del flujo completo del Caso C sobre datos sinteticos."""

import numpy as np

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
    nucleo_gaussiano_1d,
)
from psi_lab.lab1.dft import dft, idft
from psi_lab.lab1.experimentos import exp_caso


def _imagen_sintetica(alto: int = 64, ancho: int = 64) -> np.ndarray:
    """Genera una imagen sintetica determinista con bordes y gradientes."""
    _y, x = np.mgrid[:alto, :ancho]
    im = 0.2 + 0.3 * (x / ancho)
    im[16:48, 20:44] = 0.85
    im[26:38, 28:36] = 0.35
    return im


def test_integracion_dft2_e_intercambio_fase():
    """Valida DFT/IDFT 2D separable e intercambio de fase entre dos imagenes."""
    im_a = _imagen_sintetica(16, 16)
    im_b = np.rot90(im_a)

    espectro_a = dft2(im_a, dft1=dft)
    assert np.allclose(espectro_a, np.fft.fft2(im_a), atol=1e-10)

    reconstruida = np.real(idft2(espectro_a, idft1=idft))
    assert np.allclose(reconstruida, im_a, atol=1e-10)

    mezcla = intercambiar_fase(im_a, im_b)
    assert mezcla.shape == im_a.shape
    assert np.allclose(np.abs(dft2(mezcla)), np.abs(espectro_a), atol=1e-10)


def test_integracion_notch_supera_suavizado_espacial_en_estructura():
    """Verifica de punta a punta que Notch preserva mejor SSIM que suavizado 2D."""
    limpia = _imagen_sintetica(64, 64)
    contaminada = agregar_ruido_periodico(limpia, amplitud=0.25, u0=12, v0=8)

    pares = detectar_picos_periodicos(contaminada, n_pares=1, umbral_db=15)
    assert pares.shape == (1, 2, 2)

    rest_notch = aplicar_mascara_notch(
        contaminada, mascara_notch_gaussiana(limpia.shape, pares, sigma=2.5)
    )
    rest_espacial = convolucion_2d_separable(
        contaminada, nucleo_gaussiano_1d(sigma=2.5)
    )

    met_ruido = evaluar_restauracion(limpia, contaminada, max_val=1.0)
    met_notch = evaluar_restauracion(limpia, rest_notch, max_val=1.0)
    met_espacial = evaluar_restauracion(limpia, rest_espacial, max_val=1.0)

    assert met_notch["psnr_db"] > met_ruido["psnr_db"] + 8.0
    assert met_notch["ssim"] > met_espacial["ssim"]


def test_integracion_exp_caso_genera_artefactos_sin_red(tmp_path, monkeypatch):
    """Ejecuta exp_caso.generar de principio a fin sin acceso a red."""
    sintetica = (_imagen_sintetica(128, 128) * 255).astype(np.uint8)
    monkeypatch.setattr(exp_caso.data, "camera", lambda: sintetica.copy())
    monkeypatch.setattr(
        exp_caso.data, "astronaut", lambda: np.repeat(sintetica[:, :, None], 3, axis=2)
    )
    monkeypatch.setattr(
        exp_caso,
        "cargar_foto_moire",
        lambda: agregar_ruido_periodico(sintetica / 255.0, 0.2, 20, 15),
    )

    exp_caso.generar(tmp_path)

    for nombre in [
        "caso_c_magnitud_fase.png",
        "caso_c_intercambio_fase.png",
        "caso_c_espacial_vs_notch.png",
        "caso_c_espacial_vs_notch.csv",
        "caso_c_real_moire.png",
    ]:
        ruta = tmp_path / nombre
        assert ruta.is_file() and ruta.stat().st_size > 0