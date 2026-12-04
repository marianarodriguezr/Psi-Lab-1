#En esta rama se trabaja con el caso aplicado C: imagenes, donde se implementan las funciones necesarias para el caso y se generan las figuras y tablas correspondientes. La reparticion de tareas quedaria:
#Integrante de Muestreo (muestreo.py)= Tarea C.5 (Aliasing espacial y Zone Plate):Generar la imagen analítica zone plate $I(x,y) = \frac{1}{2}(1 + \cos(\pi(x^2+y^2)/M))$.    Decimar la imagen (tomar 1 de cada 2 y 1 de cada 4 píxeles) con y sin un filtro pasabajos FIR anti-aliasing previo.
#Integrante de DFT (dft.py) = Tarea C.1 (DFT 2D separable e intercambio de fase: Implementar la DFT 2D aplicando la DFT 1D por filas y luego por columnas, validando contra np.fft.fft2.     Intercambiar la fase entre dos imágenes distintas (camera y astronaut) conservando sus magnitudes para demostrar que la fase guarda la estructura visual.
#Integrante de Filtros FIR (filtros.py) = Tareas C.2 y C.3 (Ruido periódico y máscaras Notch 2D):Contaminar una imagen limpia con $A \cos(2\pi(u_0 x + v_0 y))$ y detectar los picos simétricos en el espectro centrado (fftshift).     Implementar el filtro notch rechazabanda ideal frente al notch gaussiano (mostrando el efecto de ringing del ideal).
# (Integrante de Convolución) = Tarea C.3 (Convolución espacial 2D vs. Notch frecuencial + métrica psnr) y Docker lab1. Aplicar una convolución espacial 2D con núcleo gaussiano reutilizando tu propia convolucion_fft de forma separable (filas y columnas).     Implementar a mano la función psnr() y comparar cuantitativamente (PSNR y SSIM) el desenfoque producido por la convolución espacial frente a la limpieza selectiva del filtro notch.     Verificar que compose.yaml tenga el servicio lab1 ejecutando python -m psi_lab.lab1.figuras para que docker compose run --rm lab1 genere todo en out/
#5° Integrante (o compartido si son 4) = datos.py, Tarea C.4 (Caso real sin referencia) y Tests de Integración:Crear datos.py para cargar skimage.data y sintetizar imágenes de prueba sin subir archivos pesados a Git.     Probar el filtro notch sobre una imagen real con patrón periódico (ej. foto a pantalla/moiré) y escribir tests/lab1/integration/test_caso_imagen.py usando solo datos sintéticos para el CI.

import numpy as np
from skimage.metrics import structural_similarity as ssim

from psi_lab.lab1.convolucion import convolucion_fft

"""Convolución espacial 2D y PSNR para el Caso C (Imagenes)"""

"""Funciones de procesamiento espacial y frecuencial 2D."""

def nucleo_gaussiano_1d(sigma: float, radio: int | None = None) -> np.ndarray:
    """Construye un kernel gaussiano 1D normalizado (suma igual a 1)."""
    if sigma <= 0:
        raise ValueError("El parametro sigma debe ser estrictamente positivo.")
    if radio is None:
        radio = max(1, int(np.ceil(3.0 * sigma)))

    x = np.arange(-radio, radio + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return kernel / np.sum(kernel)


def convolucion_2d_separable(
    imagen: np.ndarray,
    kernel_1d: np.ndarray,
) -> np.ndarray:
    """Aplica convolucion 2D usando un kernel 1D separable por filas y columnas.

    Extiende los bordes por replicacion (mode='edge') para evitar oscurecimiento
    en los margenes y reutiliza convolucion_fft en cada eje.
    """
    im = np.asarray(imagen, dtype=np.float64)
    k = np.asarray(kernel_1d, dtype=np.float64)
    if im.ndim != 2 or k.ndim != 1:
        raise ValueError("Se requiere una imagen 2D y un kernel 1D.")
    if k.size % 2 == 0:
        raise ValueError("El kernel 1D debe tener largo impar para centrarlo.")

    radio = k.size // 2
    filas, cols = im.shape
    im_pad = np.pad(im, pad_width=radio, mode="edge")

    # 1. Convolucion 1D a lo largo de cada fila
    intermedia = np.empty((filas + 2 * radio, cols), dtype=np.float64)
    for r in range(filas + 2 * radio):
        conv_fila = convolucion_fft(im_pad[r, :], k)
        intermedia[r, :] = conv_fila[2 * radio : 2 * radio + cols]

    # 2. Convolucion 1D a lo largo de cada columna
    salida = np.empty((filas, cols), dtype=np.float64)
    for c in range(cols):
        conv_col = convolucion_fft(intermedia[:, c], k)
        salida[:, c] = conv_col[2 * radio : 2 * radio + filas]

    return salida


def psnr(
    im_referencia: np.ndarray,
    im_evaluada: np.ndarray,
    max_val: float = 1.0,
) -> float:
    """Calcula la relacion senal/ruido pico (PSNR) en dB desde cero para evaluar fidelidad de restauracion de imagenes."""
    ref = np.asarray(im_referencia, dtype=np.float64)
    ev = np.asarray(im_evaluada, dtype=np.float64)
    if ref.shape != ev.shape:
        raise ValueError("Ambas imagenes deben tener las mismas dimensiones.")

    mse = float(np.mean((ref - ev) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((max_val**2) / mse))


def evaluar_restauracion(
    im_limpia: np.ndarray,
    im_filtrada: np.ndarray,
    max_val: float = 1.0,
) -> dict[str, float]:
    """Evalua PSNR (implementado a mano) y SSIM entre dos imagenes."""
    return {
        "psnr_db": psnr(im_limpia, im_filtrada, max_val=max_val),
        "ssim": float(ssim(im_limpia, im_filtrada, data_range=max_val)),
    }


def dft2(imagen, dft1=np.fft.fft):
    """DFT 2D separable: DFT 1D por filas y luego por columnas.
    
    dft1 es la DFT 1D a usar: np.fft.fft (rapida, para imagenes)
    o psi_lab.lab1.dft.dft (creada, validar el test con matrices pequenias)."""
    filas, columnas = imagen.shape      # Variables para representar el tamanio de la imagen
    X = np.zeros((filas, columnas), dtype=complex)      # Matriz inicializada en 0 de tamano de la imagen valores complejos

    # DFT para cada fila
    for i in range(filas):
        X[i, :] = dft1(imagen[i, :])

    # DFT para cada columna (sobre el resultado de las filas)
    for j in range(columnas):
        X[:, j] = dft1(X[:, j])

    return X


def idft2(X, idft1=np.fft.ifft):
    """DFT 2D inversa separable: IDFT 1D por filas y luego por columnas
    idft1 es la IDFT 1D a usar: np.fft.ifft (rapida, para imagenes)
    o psi_lab.lab1.dft.idft (propia, para validar en tests)"""

    filas, columnas = X.shape
    x = np.zeros((filas, columnas), dtype=complex)

    for i in range(filas):
        x[i, :] = idft1(X[i, :])

    for j in range(columnas):
        x[:, j] = idft1(x[:, j])

    return x


def intercambiar_fase(imagen_magnitud, imagen_fase):
    """Imagen con la magnitud espectral de imagen_magnitud y la fase en imagen_fase.
       Ambas imagenes deben tener mismo tamano"""

    A = dft2(imagen_magnitud)
    B = dft2(imagen_fase)

    # Se arma el espectro "mezclado"
    # C = |A| * e⁽j*fase(B)⁾

    C = np.abs(A) * np.exp(1j*np.angle(B))

    # Se devuelve a la imagen con idft2 utilizado en C (solo parte real)
    return np.real(idft2(C))
