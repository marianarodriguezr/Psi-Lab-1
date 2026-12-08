#En esta rama se trabaja con el caso aplicado C: imagenes, donde se implementan las funciones necesarias para el caso y se generan las figuras y tablas correspondientes. La reparticion de tareas quedaria:
#Integrante de Muestreo (muestreo.py)= Tarea C.5 (Aliasing espacial y Zone Plate):Generar la imagen analítica zone plate $I(x,y) = \frac{1}{2}(1 + \cos(\pi(x^2+y^2)/M))$.    Decimar la imagen (tomar 1 de cada 2 y 1 de cada 4 píxeles) con y sin un filtro pasabajos FIR anti-aliasing previo.
#Integrante de DFT (dft.py) = Tarea C.1 (DFT 2D separable e intercambio de fase: Implementar la DFT 2D aplicando la DFT 1D por filas y luego por columnas, validando contra np.fft.fft2.     Intercambiar la fase entre dos imágenes distintas (camera y astronaut) conservando sus magnitudes para demostrar que la fase guarda la estructura visual.
#Integrante de Filtros FIR (filtros.py) = Tareas C.2 y C.3 (Ruido periódico y máscaras Notch 2D):Contaminar una imagen limpia con $A \cos(2\pi(u_0 x + v_0 y))$ y detectar los picos simétricos en el espectro centrado (fftshift).     Implementar el filtro notch rechazabanda ideal frente al notch gaussiano (mostrando el efecto de ringing del ideal).
# (Integrante de Convolución) = Tarea C.3 (Convolución espacial 2D vs. Notch frecuencial + métrica psnr) y Docker lab1. Aplicar una convolución espacial 2D con núcleo gaussiano reutilizando tu propia convolucion_fft de forma separable (filas y columnas).     Implementar a mano la función psnr() y comparar cuantitativamente (PSNR y SSIM) el desenfoque producido por la convolución espacial frente a la limpieza selectiva del filtro notch.     Verificar que compose.yaml tenga el servicio lab1 ejecutando python -m psi_lab.lab1.figuras para que docker compose run --rm lab1 genere todo en out/
#5° Integrante (o compartido si son 4) = datos.py, Tarea C.4 (Caso real sin referencia) y Tests de Integración:Crear datos.py para cargar skimage.data y sintetizar imágenes de prueba sin subir archivos pesados a Git.     Probar el filtro notch sobre una imagen real con patrón periódico (ej. foto a pantalla/moiré) y escribir tests/lab1/integration/test_caso_imagen.py usando solo datos sintéticos para el CI.

from numbers import Integral, Real

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from skimage.metrics import structural_similarity as ssim

from psi_lab.lab1.convolucion import convolucion_fft

"""Convolución espacial 2D y PSNR para el Caso C (Imagenes)"""

"""Funciones de procesamiento espacial y frecuencial 2D."""

def nucleo_gaussiano_1d(sigma: float, radio: int | None = None) -> np.ndarray:
    """Construye un kernel gaussiano 1D normalizado (suma igual a 1).
    Entradas: sigma (float > 0, desviación estándar en píxeles), radio (int, por defecto 3 sigma).
    Salida: Vector 1D float64.
    """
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
    Entradas: imagen (matriz 2D float64), kernel_1d (vector 1D de largo impar).
    Salida: Imagen filtrada 2D de iguales dimensiones que imagen.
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
    """Calcula la relacion senal/ruido pico (PSNR) en dB desde cero para evaluar fidelidad de restauracion de imagenes.
    Entradas: im_referencia, im_evaluada (matrices 2D de igual forma), max_val (float, rango dinámico de intensidad).
    Salida: float en dB (inf si MSE = 0)."""
    ref = np.asarray(im_referencia, dtype=np.float64)
    ev = np.asarray(im_evaluada, dtype=np.float64)
    if ref.shape != ev.shape:
        raise ValueError("Ambas imagenes deben tener las mismas dimensiones.")

    mse = float(np.mean((ref - ev) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((max_val**2) / mse))

#Evalúa simultáneamente fidelidad por error cuadrático (psnr) y similitud estructural (ssim).
#Salida: Diccionario {"psnr_db": float, "ssim": float}.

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


def agregar_ruido_periodico(imagen, amplitud, u0, v0):
    """
    entrada: imagen, matriz real 2D finita y no vacia / amplitud >= 0 /
        u0 y v0, ciclos horizontales y verticales, reales finitos.
    descripcion: Suma amplitud*cos(2*pi*(u0*x/ancho + v0*y/alto)) sin modificar
        la imagen ni recortar intensidades. Frecuencias fraccionarias pueden
        producir fuga, fuera de Nyquist aparece aliasing.
    salida: Imagen contaminada en punto flotante, de igual forma.
    """
    imagen = np.asarray(imagen)
    if imagen.ndim != 2 or imagen.size == 0 or not np.issubdtype(imagen.dtype, np.number) or np.iscomplexobj(imagen) or not np.all(np.isfinite(imagen)):
        raise ValueError("imagen debe ser una matriz real numerica, finita y no vacia.")
    if isinstance(amplitud, (bool, np.bool_)) or not isinstance(amplitud, Real) or not np.isfinite(amplitud) or amplitud < 0:
        raise ValueError("amplitud debe ser un numero real finito no negativo.")
    if isinstance(u0, (bool, np.bool_)) or not isinstance(u0, Real) or not np.isfinite(u0):
        raise ValueError("u0 debe ser un numero real finito de ciclos horizontales.")
    if isinstance(v0, (bool, np.bool_)) or not isinstance(v0, Real) or not np.isfinite(v0):
        raise ValueError("v0 debe ser un numero real finito de ciclos verticales.")

    alto, ancho = imagen.shape
    # Las filas representan y y las columnas x, ogrid evita dos matrices completas.
    y, x = np.ogrid[:alto, :ancho]
    fase = 2 * np.pi * (u0 * (x / ancho) + v0 * (y / alto))
    ruido = amplitud * np.cos(fase)
    # La suma en flotante evita truncar el ruido o desbordar imagenes enteras.
    # Recortar a [0, 1] o [0, 255] alteraria el coseno y su espectro.
    return imagen.astype(np.float64, copy=False) + ruido


def detectar_picos_periodicos(imagen, n_pares=1, radio_dc=5, separacion=3, umbral_db=20, metodo="contraste"):
    """
    entrada: imagen, matriz real 2D finita y no vacia / n_pares, entero > 0 /
        radio_dc >= 0 y separacion entera > 0, en bins / umbral_db >= 0 /
        metodo, "contraste" o "potencia".
    descripcion: Busca maximos del espectro centrado segun su contraste con
        ocho vecinos, excluyendo continua. Usa vecindades periodicas y agrupa
        conjugados. El metodo potencia busca concentraciones mas anchas:
        suaviza la potencia con sigma 3, estima el fondo con sigma 25 y busca
        maximos en vecindades de 15 bins. Ordena por sqrt(potencia suavizada)
        * (potencia suavizada / fondo - 1). El umbral compara amplitudes
        con ocho vecinos en contraste, o potencia suavizada con fondo en potencia.
        Las texturas naturales y la fuga pueden afectar la deteccion.
    salida: Indices (fila, columna) en un array (K, 2, 2), con K <= n_pares,
        K = 0 si no hay detecciones.
    """
    imagen = np.asarray(imagen)
    if imagen.ndim != 2 or imagen.size == 0 or not np.issubdtype(imagen.dtype, np.number) or np.iscomplexobj(imagen) or not np.all(np.isfinite(imagen)):
        raise ValueError("imagen debe ser una matriz real numerica, finita y no vacia.")
    if isinstance(n_pares, (bool, np.bool_)) or not isinstance(n_pares, Integral) or n_pares <= 0:
        raise ValueError("n_pares debe ser un entero positivo.")
    if isinstance(radio_dc, (bool, np.bool_)) or not isinstance(radio_dc, Real) or not np.isfinite(radio_dc) or radio_dc < 0:
        raise ValueError("radio_dc debe ser un numero real finito no negativo.")
    if isinstance(separacion, (bool, np.bool_)) or not isinstance(separacion, Integral) or separacion <= 0:
        raise ValueError("separacion debe ser un entero positivo.")
    if isinstance(umbral_db, (bool, np.bool_)) or not isinstance(umbral_db, Real) or not np.isfinite(umbral_db) or umbral_db < 0:
        raise ValueError("umbral_db debe ser un numero real finito no negativo.")
    if metodo not in ("contraste", "potencia"):
        raise ValueError("metodo debe ser 'contraste' o 'potencia'.")

    magnitud = np.abs(np.fft.fftshift(np.fft.fft2(imagen.astype(np.float64, copy=False))))
    if np.max(magnitud) == 0:
        return np.empty((0, 2, 2), dtype=int)
    # FFT se permite en el caso aplicado. El piso relativo evita detectar redondeo.
    piso = np.max(magnitud) * 1e-12
    alto, ancho = imagen.shape
    y, x = np.ogrid[:alto, :ancho]
    validos = (y - alto // 2)**2 + (x - ancho // 2)**2 > radio_dc**2
    if metodo == "contraste":
        vecinos = np.stack([
            np.roll(magnitud, shift=(dy, dx), axis=(0, 1))
            for dy in [-1, 0, 1] for dx in [-1, 0, 1] if (dy, dx) != (0, 0)
        ])
        fondo = np.maximum(np.median(vecinos, axis=0), piso)
        puntuacion = 20 * np.log10(np.maximum(magnitud, piso) / fondo)
        validos &= (magnitud > piso) & (magnitud >= np.max(vecinos, axis=0)) & (puntuacion >= umbral_db)
    else:
        # Normalizar antes de elevar al cuadrado evita desbordar la potencia.
        potencia = (magnitud / np.max(magnitud))**2
        suavizada = gaussian_filter(potencia, sigma=3, mode="wrap")
        fondo = gaussian_filter(potencia, sigma=25, mode="wrap")
        relacion = suavizada / np.maximum(fondo, 1e-15)
        contraste_db = 10 * np.log10(np.maximum(relacion, 1e-15))
        puntuacion = np.sqrt(suavizada) * np.maximum(relacion - 1, 0)
        # SciPy solo auxilia el suavizado y los maximos, el agrupamiento es propio.
        validos &= (suavizada == maximum_filter(suavizada, size=15, mode="wrap")) & (puntuacion > 0) & (contraste_db >= umbral_db)

    pares = []
    while len(pares) < n_pares and np.any(validos):
        fila, columna = np.unravel_index(np.argmax(np.where(validos, puntuacion, -np.inf)), imagen.shape)
        # En dimensiones impares, el conjugado no es simplemente (alto-fila, ancho-columna).
        conjugado = ((2 * (alto // 2) - fila) % alto, (2 * (ancho // 2) - columna) % ancho)
        validos[fila, columna] = False
        if conjugado == (fila, columna) or not validos[conjugado]:
            continue
        pares.append(((fila, columna), conjugado))
        # Suprimir ambos entornos evita contar otra vez el mismo par o sus vecinos.
        for cy, cx in pares[-1]:
            dy = np.minimum(np.abs(y - cy), alto - np.abs(y - cy))
            dx = np.minimum(np.abs(x - cx), ancho - np.abs(x - cx))
            validos &= dy**2 + dx**2 > separacion**2
    return np.asarray(pares, dtype=int).reshape(-1, 2, 2)


def _validar_pares_notch(forma, pares):
    """
    entrada: forma, dimensiones de la mascara / pares, indices conjugados.
    descripcion: Valida las dimensiones y los pares para ambas mascaras notch.
    salida: Alto, ancho y array entero de pares.
    """
    forma = np.asarray(forma)
    if forma.ndim != 1 or forma.size != 2 or not np.issubdtype(forma.dtype, np.integer) or np.any(forma <= 0):
        raise ValueError("forma debe contener dos dimensiones enteras positivas.")
    alto, ancho = map(int, forma)
    pares = np.asarray(pares)
    # [] representa tambien la ausencia de detecciones.
    if pares.shape == (0,):
        pares = np.empty((0, 2, 2), dtype=int)
    if pares.ndim != 3 or pares.shape[1:] != (2, 2) or not np.issubdtype(pares.dtype, np.integer):
        raise ValueError("pares debe ser un array entero de forma (K, 2, 2).")
    if np.any(pares < 0) or np.any(pares[:, :, 0] >= alto) or np.any(pares[:, :, 1] >= ancho):
        raise ValueError("pares contiene indices fuera de la forma indicada.")
    pares = pares.astype(np.int64, copy=False)
    conjugados = (2 * np.array([alto // 2, ancho // 2]) - pares[:, 0]) % forma
    if not np.array_equal(pares[:, 1], conjugados):
        raise ValueError("pares debe contener puntos conjugados del espectro centrado.")
    return alto, ancho, pares


def mascara_notch_ideal(forma, pares, radio=3):
    """
    entrada: forma, (alto, ancho) enteros positivos / pares conjugados (K, 2, 2) /
        radio, real finito >= 0 en bins DFT.
    descripcion: Anula discos periodicos de radio indicado, incluida su frontera.
        Radio cero elimina solo los centros, sin pares conserva todo. Puede
        producir ringing y eliminar continua si el radio la alcanza.
    salida: Mascara binaria real de igual forma, alineada con el espectro centrado.
    """
    if isinstance(radio, (bool, np.bool_)) or not isinstance(radio, Real) or not np.isfinite(radio) or radio < 0:
        raise ValueError("radio debe ser un numero real finito no negativo.")
    alto, ancho, pares = _validar_pares_notch(forma, pares)
    mascara = np.ones((alto, ancho), dtype=float)
    y, x = np.ogrid[:alto, :ancho]
    for par in pares:
        for cy, cx in par:
            # La DFT es periodica: un disco puede continuar por el borde opuesto.
            dy = np.minimum(np.abs(y - cy), alto - np.abs(y - cy))
            dx = np.minimum(np.abs(x - cx), ancho - np.abs(x - cx))
            mascara[dy**2 + dx**2 <= radio**2] = 0
    return mascara


def mascara_notch_gaussiana(forma, pares, sigma=3):
    """
    entrada: forma, (alto, ancho) enteros positivos / pares conjugados (K, 2, 2) /
        sigma, real finito > 0 en bins DFT.
    descripcion: Multiplica factores 1-exp(-D²/(2*sigma²)) con distancias
        periodicas. Mas sigma ensancha el rechazo y puede atenuar continua.
        Sin pares conserva todo, no repite centros ni normaliza la mascara.
    salida: Mascara real entre cero y uno, alineada con el espectro centrado.
    """
    if isinstance(sigma, (bool, np.bool_)) or not isinstance(sigma, Real) or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma debe ser un numero real finito positivo.")
    alto, ancho, pares = _validar_pares_notch(forma, pares)
    mascara = np.ones((alto, ancho), dtype=float)
    y, x = np.ogrid[:alto, :ancho]
    for cy, cx in np.unique(pares.reshape(-1, 2), axis=0):
        dy = np.minimum(np.abs(y - cy), alto - np.abs(y - cy))
        dx = np.minimum(np.abs(x - cx), ancho - np.abs(x - cx))
        # expm1 evalua exp(z)-1 con precision incluso cuando z esta cerca de cero.
        # Los limites numericos para sigma extremo dan factores cero o uno.
        with np.errstate(over="ignore", under="ignore"):
            exponente = -0.5 * ((dy / sigma)**2 + (dx / sigma)**2)
            mascara *= -np.expm1(exponente)
    return mascara


def aplicar_mascara_notch(imagen, mascara):
    """
    entrada: imagen, matriz real 2D finita y no vacia / mascara, real o booleana,
        finita, entre cero y uno, de igual forma y con simetria conjugada centrada.
    descripcion: Multiplica la FFT centrada por la mascara y reconstruye con
        ifftshift e ifft2. No modifica las entradas ni recorta intensidades.
        Sin padding, el filtrado periodico puede generar efectos de borde.
    salida: Imagen real en punto flotante, de igual forma.
    """
    imagen = np.asarray(imagen)
    mascara = np.asarray(mascara)
    if imagen.ndim != 2 or imagen.size == 0 or not np.issubdtype(imagen.dtype, np.number) or np.iscomplexobj(imagen) or not np.all(np.isfinite(imagen)):
        raise ValueError("imagen debe ser una matriz real numerica, finita y no vacia.")
    if mascara.shape != imagen.shape or mascara.dtype.kind not in "biuf" or not np.all(np.isfinite(mascara)):
        raise ValueError("mascara debe ser real o booleana, finita y de igual forma que imagen.")
    if np.any(mascara < 0) or np.any(mascara > 1):
        raise ValueError("mascara debe tener valores entre cero y uno.")

    alto, ancho = imagen.shape
    # El indice de continua en el espectro centrado es (alto//2, ancho//2).
    iy = (2 * (alto // 2) - np.arange(alto)) % alto
    ix = (2 * (ancho // 2) - np.arange(ancho)) % ancho
    if not np.allclose(mascara, mascara[np.ix_(iy, ix)], rtol=1e-12, atol=1e-14):
        raise ValueError("mascara debe conservar la simetria conjugada del espectro centrado.")

    espectro = np.fft.fftshift(np.fft.fft2(imagen.astype(np.float64, copy=False)))
    # ifftshift es necesario tambien en tamaños impares: no equivale siempre a fftshift.
    salida = np.fft.ifft2(np.fft.ifftshift(espectro * mascara))
    return salida.real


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
