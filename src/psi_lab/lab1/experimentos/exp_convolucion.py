"""Experimentos de la parte comun para convolucion lineal y FFT."""

import time
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from psi_lab.lab1.convolucion import convolucion_directa, convolucion_fft


def _fig_circular_vs_lineal(out_path: Path) -> None:
    """Compara convolucion lineal exacta vs. circular (sin zero-padding)."""
    n_x = 64
    n_h = 20
    n = np.arange(n_x)

    # Pulso al final de x para evidenciar el plegamiento (wrap-around)
    x = np.zeros(n_x)
    x[45:60] = 1.0

    # Respuesta al impulso exponencial de largo M = 20
    h = 0.85 ** np.arange(n_h)

    y_lineal = convolucion_directa(x, h)
    # Convolucion circular: FFT de largo N = 64 (sin rellenar hasta N + M - 1)
    y_circular = np.fft.irfft(
        np.fft.rfft(x, n=n_x) * np.fft.rfft(h, n=n_x),
        n=n_x,
    )
    error = np.abs(y_lineal[:n_x] - y_circular)

    fig = Figure(figsize=(9, 6))
    ax1, ax2 = fig.subplots(2, 1, sharex=True)

    ax1.plot(
        np.arange(y_lineal.size),
        y_lineal,
        label="Lineal exacta (N + M - 1)",
        lw=1.8,
    )
    ax1.plot(
        n,
        y_circular,
        "--",
        label="Circular sin zero-padding (N)",
        lw=1.6,
    )
    ax1.axvspan(
        0,
        n_h - 2,
        color="tab:red",
        alpha=0.12,
        label="Zona de solapamiento (0 a M-2)",
    )
    ax1.set_ylabel("Amplitud")
    ax1.set_title("Convolucion lineal vs. circular (efecto de omitir zero-padding)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.stem(n, error, linefmt="tab:red", markerfmt="ro", basefmt=" ")
    ax2.set_xlabel("Indice de muestra n")
    ax2.set_ylabel("|y_lineal[n] - y_circular[n]|")
    ax2.set_title("Error absoluto por plegamiento de la cola sobre el inicio")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path / "conv_circular_vs_lineal.png", dpi=150)


def _fig_tiempos_cruce(out_path: Path) -> int | None:
    """Mide el largo de filtro M* a partir del cual conviene usar FFT."""
    rng = np.random.default_rng(123)
    n_x = 8192
    x = rng.standard_normal(n_x)
    largos_m = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    repeticiones = 30

    tiempos_dir = []
    tiempos_fft = []

    for m in largos_m:
        h = rng.standard_normal(m)
        convolucion_directa(x, h)
        convolucion_fft(x, h)

        t0 = time.perf_counter()
        for _ in range(repeticiones):
            convolucion_directa(x, h)
        tiempos_dir.append((time.perf_counter() - t0) / repeticiones * 1e3)

        t0 = time.perf_counter()
        for _ in range(repeticiones):
            convolucion_fft(x, h)
        tiempos_fft.append((time.perf_counter() - t0) / repeticiones * 1e3)

    t_dir = np.array(tiempos_dir)
    t_fft = np.array(tiempos_fft)
    cruces = np.where(t_fft < t_dir)[0]
    m_cruce = largos_m[cruces[0]] if cruces.size > 0 else None

    fig = Figure(figsize=(8, 5))
    ax = fig.subplots(1, 1)
    ax.loglog(largos_m, t_dir, "o-", label="Directa O(N * M)", lw=1.8)
    ax.loglog(largos_m, t_fft, "s-", label="FFT con zero-padding O(L log L)", lw=1.8)
    if m_cruce is not None:
        ax.axvline(
            m_cruce,
            color="tab:green",
            ls="--",
            label=f"Punto de cruce M* = {m_cruce}",
        )

    ax.set_xlabel("Largo del filtro M [muestras] (con N = 8192 fijo)")
    ax.set_ylabel("Tiempo promedio por ejecucion [ms]")
    ax.set_title("Complejidad computacional: Convolucion Directa vs. FFT")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path / "conv_tiempos_cruce.png", dpi=150)
    return m_cruce

# out_dir carpeta donde se van a guardar las figuras
# Esta es la misma funcion para todos los exp
def generar(out_dir="out"): 
    """Generar las figuras y tablas de esta seccion en out_dir"""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    _fig_circular_vs_lineal(out_path)
    m_cruce = _fig_tiempos_cruce(out_path)
    print(f"exp_convolucion: figuras generadas en '{out_path}' (cruce M* = {m_cruce})")

# Ejecuta el archivo solo
if __name__ == "__main__":
    generar() #Utiliza la carpeta out