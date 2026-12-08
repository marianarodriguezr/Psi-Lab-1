# PSI 2-2026 - Laboratorio 1

Repositorio del grupo para el Laboratorio 1 de **Procesamiento de Señales e Imágenes (13318)**, Universidad de Santiago de Chile (USACH).

[![CI](https://github.com/marianarodriguezr/Psi-Lab-1/actions/workflows/ci.yml/badge.svg)](https://github.com/marianarodriguezr/Psi-Lab-1/actions/workflows/ci.yml)

**Integrantes:**
- Sofía Albornoz Vergara
- Natalia Valdes Ovalle
- Lucas Villaseca Nieva
- Mariana Rodriguez Rojas

## Estructura del Proyecto
- `src/psi_lab/lab1/`: Paquete instalable con los módulos de la Parte Común (`muestreo.py`, `dft.py`, `convolucion.py`, `filtros.py`), el Caso Aplicado C (`caso_c_imagen.py`, `datos.py`) y los scripts de experimentos (`experimentos/`).
- `tests/lab1/`: Pruebas automatizadas unitarias (`unit/`) y de integración (`integration/`).
- `informe/`: Informe técnico breve (`lab1.pdf`).
- `out/`: Carpeta local donde se exportan las figuras y tablas generadas (excluida de Git).

## Instalación Local (sin Docker)
Crear el entorno virtual e instalar el paquete en modo editable junto con las dependencias de desarrollo:
```bash
python3 -m venv .venv
source .venv/bin/activate  # En Linux / macOS
# .venv\Scripts\Activate.ps1     # En Windows (PowerShell)

pip install --upgrade pip
pip install -e ".[dev]"
```

## Verificar estilo de código, ejecutar la suite completa de pruebas y generar las figuras y tablas en out/:

```Bash
ruff check .
pytest -v
python -m psi_lab.lab1.figuras
```

## Ejecución con Docker

Construir las imágenes y ejecutar la suite completa de pruebas (unitarias e integración):
```bash
docker compose build
docker compose run --rm tests
```

## Reproducir todas las figuras y tablas del Laboratorio 1 en la carpeta local out/
```bash
docker compose run --rm lab1
```

## Interfaz Pública del Paquete (psi_lab.lab1)

1. Muestreo y Aliasing (psi_lab.lab1.muestreo)\
muestrear(fun, fs, duracion): Evalúa fun(t) a frecuencia de muestreo fs [Hz] durante duracion [s]. Retorna (t, x).\
frecuencia_alias(f, fs): Calcula la frecuencia aparente [Hz] tras el plegamiento espectral al muestrear f [Hz] a tasa fs [Hz].\
generar_zone_plate(n=512, m=None): Genera una imagen sintética zone plate 2D de n x n píxeles con intensidad normalizada en [0, 1].\
reducir_imagen(imagen, factor, antialias=False, n_coef=101): Decima una imagen 2D por un factor entero (2, 4, etc.), aplicando opcionalmente un filtro pasabajos FIR 2D separable anti-aliasing.\

2. Transformada Discreta de Fourier (psi_lab.lab1.dft)\
dft(x) / idft(X): Cálculo directo de la DFT e IDFT 1D ($\mathcal{O}(N^2)$) sobre arreglos 1D.\
fft_manual(x): Implementación recursiva radix-2 ($\mathcal{O}(N \log_2 N)$) para señales de largo potencia de 2.\
ventana(tipo, n): Genera ventanas espectrales ("rectangular", "hann", "hamming") de largo n.\

3. Convolución Lineal (psi_lab.lab1.convolucion)\
convolucion_directa(x, h): Convolución lineal discreta de largo $N + M - 1$ mediante suma directa en el tiempo ($\mathcal{O}(N \cdot M)$). Recibe x (largo $N$) y h (largo $M$).\
convolucion_fft(x, h): Convolución lineal exacta en frecuencia mediante zero-padding hasta potencia de 2 $L \ge N + M - 1$ ($\mathcal{O}(L \log_2 L)$). Recibe x (largo $N$) y h (largo $M$).\

4. Filtros FIR (psi_lab.lab1.filtros)\
fir_pasabajos(fc, fs, n_coef, ventana="hamming"): Diseña un filtro FIR pasabajos de fase lineal con corte fc [Hz], tasa fs [Hz] y largo impar. n_coef.\
filtrar(x, h): Aplica un filtro FIR de coeficientes h sobre la señal 1D x.\

5. Procesamiento de Imágenes 2D (psi_lab.lab1.caso_c_imagen)\
dft2(imagen, dft1=np.fft.fft) / idft2(X, idft1=np.fft.ifft): DFT e IDFT bidimensional separable por filas y columnas.\
intercambiar_fase(imagen_magnitud, imagen_fase): Reconstruye una imagen 2D combinando la magnitud espectral de la primera con la fase de la segunda.\
detectar_picos_periodicos(imagen, n_pares=1, radio_dc=5, separacion=3, umbral_db=20): Detecta pares de picos conjugados de interferencia periódica en el espectro centrado.\
mascara_notch_ideal(forma, pares, radio=3) / mascara_notch_gaussiana(forma, pares, sigma=3): Construyen máscaras rechazabanda 2D en frecuencia (en bins DFT).\
aplicar_mascara_notch(imagen, mascara): Filtra una imagen 2D en frecuencia aplicando una máscara con simetría conjugada.\
nucleo_gaussiano_1d(sigma, radio=None): Genera un kernel gaussiano 1D normalizado ($\sum k[n] = 1$) para sigma [px].\
convolucion_2d_separable(imagen, kernel_1d): Aplica filtrado espacial 2D separable por filas y columnas reutilizando convolucion_fft con replicación de bordes.\
psnr(im_referencia, im_evaluada, max_val=1.0): Calcula la relación señal/ruido pico en decibeles [dB].\
evaluar_restauracion(im_limpia, im_filtrada, max_val=1.0): Retorna {"psnr_db": float, "ssim": float} evaluando fidelidad cuadrática y similitud estructural.\
