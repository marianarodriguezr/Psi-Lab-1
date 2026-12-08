from numbers import Integral, Real

import numpy as np

from psi_lab.lab1.filtros import filtrar, fir_pasabajos

"""
Funcion muestrear : Calcula los instantes tn y los evalua con fun
Entrada: fun (funcion matematica que se va a evaluar)
         fs (frecuencia de muestreo)
         duracion (duracion de señal en segundos)
"""
def muestrear(fun, fs, duracion):

    # Comprobar argumentos validos para muestreo
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs debe ser positiva y finita")

    if not np.isfinite(duracion) or duracion < 0:
        raise ValueError("duration debe ser mayor a 0 y finita")

    # Generar indices
    n = np.arange(int(np.ceil(fs * duracion)))

    # Convertir indices en tiempos que esten dentro del intervalo
    t = n / fs
    t = t[t < duracion]

    # Evaluar funcion en cada instante
    x = np.asarray([fun(ti) for ti in t])

    return t, x


"""
Funcion frecuencia_alias(f, fs) : calcula la frecuencia aparente de una señal muestreada
Entrada: f (frecuencia original)
         fs (frecuencia de muestreo)
"""

def frecuencia_alias(f, fs):

    # Comprobar argumentos validos
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs debe ser positiva y finita")

    if not np.isfinite(f):
        raise ValueError("f debe ser finito")

    # Ejecutar formula
    alias = abs((f + fs/2) % fs - fs / 2)

    return alias



def generar_zone_plate(n=512, m=None):
    """
    Genera una imagen sintetica de anillos concentricos.

    n: tamaño de la imagen (n x n).
    m: parametro que controla la frecuencia espacial.

    Retorna una imagen 2D con valores entre 0 y 1.
    """

    # Comprobar que n sea un entero mayor o igual a 2.
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 2:
        raise ValueError("n debe ser un entero mayor o igual a 2")

    # Si no se entrega m, se utiliza el tamaño de la imagen.
    if m is None:
        m = n

    # Comprobar que m sea positivo y finito.
    if (
        isinstance(m, bool)
        or not isinstance(m, Real)
        or not np.isfinite(m)
        or m <= 0
    ):
        raise ValueError("m debe ser real, positivo y finito")

    # Generar las coordenadas de los pixeles.
    # Se resta n//2 para situar el origen en el centro.
    coordenadas = np.arange(n, dtype=float) - n // 2

    # Construir las matrices de coordenadas x e y.
    x, y = np.meshgrid(coordenadas, coordenadas)

    # Calcular la intensidad mediante la ecuacion:
    # I(x,y) = 0.5 * (1 + cos(pi*(x^2+y^2)/m))
    imagen = 0.5 * (
        1 + np.cos(np.pi * (x**2 + y**2) / m)
    )

    # Devolver la imagen generada.
    return imagen


def reducir_imagen(imagen, factor, antialias=False, n_coef=101):
    """
    Reduce una imagen mediante decimacion.

    imagen: matriz bidimensional original.
    factor: factor de reduccion (2, 4, etc.).
    antialias: activa o desactiva el filtrado previo.
    n_coef: cantidad de coeficientes del filtro FIR.

    Retorna la imagen reducida.
    """

    # Convertir la imagen a un arreglo de valores reales.
    datos = np.asarray(imagen, dtype=float)

    # Comprobar que sea una matriz 2D no vacia y finita.
    if (
        datos.ndim != 2
        or datos.size == 0
        or not np.all(np.isfinite(datos))
    ):
        raise ValueError("La imagen debe ser 2D y contener valores finitos")

    # Comprobar que el factor de reduccion sea valido.
    if (
        isinstance(factor, bool)
        or not isinstance(factor, Integral)
        or factor < 2
    ):
        raise ValueError("El factor debe ser un entero mayor o igual a 2")

    # Si antialias es verdadero, filtramos antes de reducir.
    if antialias:

        # Frecuencia de muestreo normalizada.
        fs = 1.0

        # Frecuencia de corte inferior al nuevo Nyquist.
        fc = 0.4 / factor

        # Diseñar el filtro FIR pasabajos con ventana Hamming.
        h = fir_pasabajos(fc, fs, n_coef, ventana="hamming")

        # Calcular el radio del filtro.
        radio = len(h) // 2

        # Extender la imagen reflejando los bordes.
        # Esto reduce los efectos de borde del filtrado.
        extendida = np.pad(
            datos,
            ((radio, radio), (radio, radio)),
            mode="reflect",
        )

        # Aplicar el FIR horizontalmente sobre cada fila.
        filtrado_filas = np.apply_along_axis(
            filtrar, 1, extendida, h
        )

        # Aplicar el FIR verticalmente sobre cada columna.
        filtrado_columnas = np.apply_along_axis(
            filtrar, 0, filtrado_filas, h
        )

        # Eliminar los bordes adicionales utilizados.
        datos = filtrado_columnas[
            radio:-radio,
            radio:-radio,
        ]

    # Decimar tomando un pixel cada "factor".
    # Por ejemplo, factor=2 toma uno de cada dos pixeles.
    imagen_reducida = datos[::factor, ::factor]

    # Retornar la nueva imagen.
    return imagen_reducida
