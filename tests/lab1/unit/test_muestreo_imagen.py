
"""Pruebas de muestreo espacial del Caso C.5."""

import numpy as np
import pytest

from psi_lab.lab1.muestreo import generar_zone_plate, reducir_imagen


def test_zone_plate():
    """Comprueba las dimensiones e intensidades de la imagen."""

    # Generar una Zone Plate de 64 x 64 pixeles.
    imagen = generar_zone_plate(64)

    # Comprobar que tenga las dimensiones correctas.
    assert imagen.shape == (64, 64)

    # Verificar que el pixel central tenga intensidad maxima.
    assert np.isclose(imagen[32, 32], 1.0)

    # Verificar que todos los valores esten entre 0 y 1.
    assert np.all(imagen >= 0)
    assert np.all(imagen <= 1)


@pytest.mark.parametrize("factor", [2, 4])
def test_reduccion_sin_filtro(factor):
    """Verifica la decimacion de imagenes."""

    # Crear una matriz con valores conocidos.
    imagen = np.arange(64 * 64).reshape(64, 64)

    # Reducir utilizando nuestra funcion.
    resultado = reducir_imagen(
        imagen, factor, antialias=False
    )

    # Calcular directamente los pixeles esperados.
    esperado = imagen[::factor, ::factor]

    # Comprobar que ambas matrices coincidan.
    np.testing.assert_array_equal(resultado, esperado)


def test_filtro_conserva_imagen_constante():
    """Comprueba que el FIR conserve una imagen uniforme."""

    # Crear una imagen blanca de 32 x 32 pixeles.
    imagen = np.ones((32, 32))

    # Reducir por cuatro aplicando previamente el filtro FIR.
    resultado = reducir_imagen(
        imagen,
        factor=4,
        antialias=True,
        n_coef=31,
    )

    # Comprobar las dimensiones finales.
    assert resultado.shape == (8, 8)

    # La intensidad debe mantenerse aproximadamente en uno.
    np.testing.assert_allclose(
        resultado,
        np.ones((8, 8)),
        atol=1e-12,
    )


def test_filtro_atenua_frecuencia_alta():
    """Comprueba la atenuacion de frecuencias espaciales altas."""

    # Crear las coordenadas de una imagen de 64 x 64.
    filas, columnas = np.indices((64, 64))

    # Generar un patron alternado de pixeles blancos y negros.
    imagen = ((filas + columnas) % 2).astype(float)

    # Reducir la imagen sin filtro antialiasing.
    sin_filtro = reducir_imagen(
        imagen, factor=2, antialias=False
    )

    # Reducir la imagen aplicando el filtro FIR.
    con_filtro = reducir_imagen(
        imagen, factor=2, antialias=True, n_coef=63
    )

    # Calcular la desviacion respecto al gris medio.
    desviacion_sin = np.mean(np.abs(sin_filtro - 0.5))
    desviacion_con = np.mean(np.abs(con_filtro - 0.5))

    # El filtro debe reducir la variacion de alta frecuencia.
    assert desviacion_con < desviacion_sin


def test_parametros_invalidos():
    """Verifica que las funciones rechacen valores incorrectos."""

    # El tamaño no puede ser negativo.
    with pytest.raises(ValueError):
        generar_zone_plate(-1)

    # El factor no puede ser menor a dos.
    with pytest.raises(ValueError):
        reducir_imagen(np.ones((16, 16)), 0)

    # La entrada debe ser una imagen bidimensional.
    with pytest.raises(ValueError):
        reducir_imagen(np.ones(16), 2)
