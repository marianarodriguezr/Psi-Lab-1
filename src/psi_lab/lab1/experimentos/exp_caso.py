"""Experimentos C.1, C.2 y C.3: DFT 2D, intercambio de fase y filtros notch."""

import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import data

from psi_lab.lab1.caso_c_imagen import (
    agregar_ruido_periodico,
    aplicar_mascara_notch,
    convolucion_2d_separable,
    detectar_picos_periodicos,
    dft2,
    evaluar_restauracion,
    intercambiar_fase,
    mascara_notch_gaussiana,
    mascara_notch_ideal,
    nucleo_gaussiano_1d,
)
from psi_lab.lab1.datos import cargar_astronaut, cargar_camera, cargar_foto_moire


def _guardar_csv(ruta, filas):
    """
    entrada: ruta, archivo de destino / filas, lista de mediciones.
    descripcion: Exporta columnas con nombres y conserva la precision numerica.
    salida: Archivo CSV.
    """
    with ruta.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def _comparar_notch(out_dir):
    """
    entrada: out_dir, directorio de resultados.
    descripcion: Contamina camera, detecta picos sin conocer sus frecuencias
        y compara las mascaras ideal y gaussiana con anchos 1, 3 y 5 bins.
    salida: Figuras, metricas PSNR/SSIM y tabla de picos.
    """
    limpia = data.camera().astype(np.float64) / 255
    contaminada = agregar_ruido_periodico(limpia, 0.2, 40, 25)
    pares = detectar_picos_periodicos(contaminada)
    if pares.shape[0] == 0:
        raise ValueError("El detector no encontro picos para el experimento notch.")
    alto, ancho = limpia.shape
    picos = [
        {"par": i, "fila": int(fila), "columna": int(columna), "u_bin": int(columna - ancho // 2), "v_bin": int(fila - alto // 2)}
        for i, par in enumerate(pares) for fila, columna in par
    ]
    _guardar_csv(out_dir / "picos_detectados.csv", picos)

    filas = [{"metodo": "contaminada", "ancho_bins": 0, **evaluar_restauracion(limpia, contaminada)}]
    resultados = {}
    for anchura in [1, 3, 5]:
        for nombre, constructor in [("ideal", mascara_notch_ideal), ("gaussiana", mascara_notch_gaussiana)]:
            mascara = constructor(limpia.shape, pares, anchura)
            restaurada = aplicar_mascara_notch(contaminada, mascara)
            filas.append({"metodo": nombre, "ancho_bins": anchura, **evaluar_restauracion(limpia, restaurada)})
            if anchura == 3:
                resultados[nombre] = (mascara, restaurada)
    _guardar_csv(out_dir / "metricas.csv", filas)

    fig, ejes = plt.subplots(2, 2, figsize=(10, 10))
    try:
        imagenes = [limpia, contaminada, resultados["ideal"][1], resultados["gaussiana"][1]]
        titulos = ["Original", "Ruido periodico: A = 0,2, u = 40, v = 25", "Notch ideal: radio = 3 bins", "Notch gaussiana: sigma = 3 bins"]
        for eje, imagen, titulo in zip(ejes.flat, imagenes, titulos):
            # La escala visual es comun, los datos usados en las metricas no se recortan.
            eje.imshow(imagen, cmap="gray", vmin=0, vmax=1)
            eje.set_title(titulo)
            eje.axis("off")
        fig.suptitle("C.2–C.3 · Restauracion con picos detectados automaticamente")
        fig.tight_layout()
        fig.savefig(out_dir / "comparacion_notch.png", dpi=160)
        fig.savefig(out_dir / "comparacion_notch.pdf")
    finally:
        plt.close(fig)

    fig, ejes = plt.subplots(1, 3, figsize=(15, 5))
    try:
        magnitud = np.abs(np.fft.fftshift(np.fft.fft2(contaminada)))
        db = 20 * np.log10(np.maximum(magnitud / np.max(magnitud), 1e-8))
        grafico = ejes[0].imshow(db, cmap="magma", vmin=-100, vmax=0)
        for par in pares:
            ejes[0].scatter(par[:, 1], par[:, 0], facecolors="none", edgecolors="cyan", s=100)
        ejes[0].set_title("Espectro centrado y picos detectados")
        fig.colorbar(grafico, ax=ejes[0], label="Magnitud relativa al maximo [dB]", shrink=0.7)
        for eje, nombre in zip(ejes[1:], ["ideal", "gaussiana"]):
            eje.imshow(resultados[nombre][0], cmap="gray", vmin=0, vmax=1)
            eje.set_title(f"Mascara {nombre} · ancho = 3 bins")
        for eje in ejes:
            eje.set_xlabel("Columna del espectro centrado")
            eje.set_ylabel("Fila del espectro centrado")
        fig.tight_layout()
        fig.savefig(out_dir / "espectro_mascaras.png", dpi=160)
        fig.savefig(out_dir / "espectro_mascaras.pdf")
    finally:
        plt.close(fig)


def _ringing(out_dir):
    """
    entrada: out_dir, directorio de resultados.
    descripcion: Compara las colas de respuesta a un impulso para aislar
        el efecto espacial de los rechazos abrupto y suave.
    salida: Figura de ringing y tabla de energia lejana para este diseño.
    """
    forma = (128, 128)
    impulso = np.zeros(forma)
    impulso[64, 64] = 1
    # Pares controlados para estudiar la mascara, no la deteccion sobre una foto.
    pares = np.array([[[64, 84], [64, 44]]])
    y, x = np.ogrid[:128, :128]
    lejos = (y - 64)**2 + (x - 64)**2 >= 16**2
    filas = []
    fig, ejes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    try:
        for nombre, constructor in [("ideal", mascara_notch_ideal), ("gaussiana", mascara_notch_gaussiana)]:
            mascara = constructor(forma, pares, 4)
            respuesta = aplicar_mascara_notch(impulso, mascara)
            residual = respuesta - impulso
            filas.append({
                "metodo": nombre,
                "ancho_bins": 4,
                "radio_exclusion_px": 16,
                "energia_lejana": float(np.sum(respuesta[lejos]**2)),
                "max_amplitud_lejana": float(np.max(np.abs(respuesta[lejos]))),
            })
            ejes[0].plot(np.arange(128) - 64, residual[64], label=nombre)
            ejes[1].semilogy(np.arange(128) - 64, np.maximum(np.abs(residual[64]), 1e-16), label=nombre)
        ejes[0].set(title="Respuesta a impulso menos impulso: perfil central", ylabel="Amplitud residual")
        ejes[1].set(title="Decaimiento de las oscilaciones: perfil central", ylabel="Valor absoluto del residual", xlabel="Distancia horizontal al impulso [pixeles]")
        for eje in ejes:
            eje.axvline(-16, color="gray", linestyle=":")
            eje.axvline(16, color="gray", linestyle=":")
            eje.grid(alpha=0.25)
            eje.legend()
        fig.suptitle("C.3 · Ringing: notch ideal (radio 4) frente a gaussiana (sigma 4)")
        fig.tight_layout()
        fig.savefig(out_dir / "ringing.png", dpi=160)
        fig.savefig(out_dir / "ringing.pdf")
    finally:
        plt.close(fig)
    _guardar_csv(out_dir / "ringing.csv", filas)


def _generar_notch(out_dir):
    """
    entrada: out_dir, directorio de salida ("out" por defecto).
    descripcion: Reproduce unicamente los experimentos C.2 y C.3 de ruido
        periodico y notch. Reutiliza las metricas existentes del grupo.
    salida: Figuras, tablas y metodo en la subcarpeta caso_c_notch.
    """
    destino = Path(out_dir) / "caso_c_notch"
    destino.mkdir(parents=True, exist_ok=True)
    _comparar_notch(destino)
    _ringing(destino)
    metodo = (
        "# Caso C: experimentos C.2 y C.3 de filtros notch\n\n"
        "Imagen: skimage.data.camera, convertida de uint8 a float dividiendo por 255. "
        "Se añade A*cos(2*pi*(40*x/ancho + 25*y/alto)), con A=0,2, sin recortar intensidades. "
        "Las frecuencias son ciclos por dimension y coinciden con bins DFT.\n\n"
        "El detector no recibe las frecuencias generadoras. Usa un maximo de un par, "
        "radio DC de 5 bins, separacion de 3 bins y contraste minimo de 20 dB respecto "
        "de la mediana de ocho vecinos. Una textura natural periodica puede confundirse "
        "con ruido y la fuga puede dificultar la deteccion fraccionaria.\n\n"
        "Se comparan radios ideales y sigmas gaussianos de 1, 3 y 5 bins. Radio y sigma "
        "no representan el mismo ancho efectivo: el barrido documenta sensibilidad, "
        "no una optimizacion ni una comparacion a igual banda equivalente. Las figuras "
        "usan ancho 3. Las tablas reutilizan PSNR manual y SSIM del grupo con data_range=1. "
        "Las metricas se calculan antes de cualquier recorte visual.\n\n"
        "Un notch elimina tambien contenido legitimo presente cerca de los picos. "
        "Las colas gaussianas pueden modificar la continua. La FFT opera con condiciones "
        "periodicas sin padding, las imagenes no son necesariamente periodicas y pueden "
        "aparecer efectos de borde.\n\n"
        "Para aislar el ringing se filtra un impulso central de una imagen 128x128, "
        "con picos controlados en (fila,columna)=(64,84) y (64,44), radio/sigma 4 bins. "
        "Se dibuja la respuesta menos el impulso y se mide energia y maximo absoluto "
        "en toda la region a distancia euclidea >=16 pixeles del centro. El piso de "
        "1e-16 solo afecta al grafico logaritmico. Ambos filtros pueden oscilar, "
        "se compara el alcance de sus colas en este diseño.\n\n"
        "Ejecucion desde la raiz: python -m psi_lab.lab1.experimentos.exp_caso\n\n"
        "Estas tablas cubren nuestra seccion notch. Las actividades C.4 y C.5 "
        "y la comparacion con filtrado espacial corresponden a la integracion del equipo.\n"
    )
    (destino / "metodo.md").write_text(metodo, encoding="utf-8")
    print(f"exp_caso: resultados notch guardados en {destino}")


def _magnitud_y_fase(out_dir):
    """Muestra la imagen camera, la magnitud (log) y la fase de su DFT 2D."""
    img = cargar_camera()
    img_dft2 = dft2(img)
    img_dft2 = np.fft.fftshift(img_dft2)

    # Se crea la figura
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))

    # Panel 0: original
    ax[0].imshow(img, cmap="gray")
    ax[0].set_title("Original")
    ax[0].axis("off")

    # Panel 1: la magnitud de log
    ax[1].imshow(np.log1p(np.abs(img_dft2)), cmap="gray")
    ax[1].set_title("Magnitud (log)")
    ax[1].axis("off")

    # Panel 2: la fase
    ax[2].imshow(np.angle(img_dft2), cmap="gray")
    ax[2].set_title("La fase")
    ax[2].axis("off")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "caso_c_magnitud_fase.png"))
    plt.close(fig)


def _intercambio_fase(out_dir):
    a = cargar_camera()
    b = cargar_astronaut()

    mezcla1 = intercambiar_fase(a, b) # Magnitud de a fase de b
    mezcla2 = intercambiar_fase(b, a) # Magnitud de b fase de a

    fig, ax = plt.subplots(2, 2, figsize=(10, 10)) # Se crean las figuras 2x2

    # Panel 0: Camera original
    ax[0, 0].imshow(a, cmap="gray")
    ax[0, 0].set_title("Camera original")
    ax[0, 0].axis("off")

    # Panel 1: Astronaut original
    ax[0, 1].imshow(b, cmap="gray")
    ax[0, 1].set_title("Astronaut original")
    ax[0, 1].axis("off")

    # Panel 2: Magnitud de camera + fase de astronaut
    ax[1, 0].imshow(mezcla1, cmap="gray")
    ax[1, 0].set_title("Magnitud de camera + fase de astronaut")
    ax[1, 0].axis("off")

    # Panel 3: Magnitud de astronaut + fase de camera
    ax[1, 1].imshow(mezcla2, cmap="gray")
    ax[1, 1].set_title("Magnitud de astronaut + fase de camera")
    ax[1, 1].axis("off")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "caso_c_intercambio_fase.png"))
    plt.close(fig)

def _comparar_espacial_vs_notch(out_dir):
    """Compara suavizado espacial gaussiano 2D frente a filtro notch (Tarea C.3)."""
    limpia = cargar_camera()
    contaminada = agregar_ruido_periodico(limpia, 0.2, 40, 25)
    pares = detectar_picos_periodicos(contaminada)

    # Restauracion selectiva en frecuencia (Notch gaussiano)
    mascara_notch = mascara_notch_gaussiana(limpia.shape, pares, sigma=3)
    im_notch = aplicar_mascara_notch(contaminada, mascara_notch)
    met_notch = evaluar_restauracion(limpia, im_notch)

    filas = [
        {"metodo": "contaminada", "parametro": 0.0, **evaluar_restauracion(limpia, contaminada)},
        {"metodo": "notch_gaussiana", "parametro": 3.0, **met_notch},
    ]

    # Barrido de suavizado espacial 2D separable con nucleo gaussiano
    imagenes_espaciales = {}
    for sigma in [1.5, 3.0, 4.5]:
        kernel = nucleo_gaussiano_1d(sigma)
        im_suavizada = convolucion_2d_separable(contaminada, kernel)
        met = evaluar_restauracion(limpia, im_suavizada)
        filas.append({"metodo": "gaussiana_espacial", "parametro": sigma, **met})
        imagenes_espaciales[sigma] = (im_suavizada, met)

    _guardar_csv(Path(out_dir) / "caso_c_espacial_vs_notch.csv", filas)

    # Figura comparativa 2x2: Contaminada, Notch, Espacial sigma=1.5 y sigma=4.5
    fig, ejes = plt.subplots(2, 2, figsize=(10, 10))
    try:
        met_ruido = evaluar_restauracion(limpia, contaminada)
        im_s15, met_s15 = imagenes_espaciales[1.5]
        im_s45, met_s45 = imagenes_espaciales[4.5]

        paneles = [
            (contaminada, f"Contaminada\nPSNR={met_ruido['psnr_db']:.2f} dB | SSIM={met_ruido['ssim']:.3f}"),
            (im_notch, f"Notch Gaussiano (sigma=3)\nPSNR={met_notch['psnr_db']:.2f} dB | SSIM={met_notch['ssim']:.3f}"),
            (im_s15, f"Espacial Gaussiana (sigma=1.5)\nPSNR={met_s15['psnr_db']:.2f} dB | SSIM={met_s15['ssim']:.3f}"),
            (im_s45, f"Espacial Gaussiana (sigma=4.5)\nPSNR={met_s45['psnr_db']:.2f} dB | SSIM={met_s45['ssim']:.3f}"),
        ]
        for eje, (img, titulo) in zip(ejes.flat, paneles):
            eje.imshow(img, cmap="gray", vmin=0, vmax=1)
            eje.set_title(titulo)
            eje.axis("off")

        fig.suptitle("C.3 · Filtrado selectivo Notch vs. Suavizado espacial gaussiano 2D")
        fig.tight_layout()
        fig.savefig(Path(out_dir) / "caso_c_espacial_vs_notch.png", dpi=160)
    finally:
        plt.close(fig)

def _caso_real_moire(out_dir):
    """Compara la foto real y el notch ajustado, sin referencia limpia (C.4)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    imagen = cargar_foto_moire()
    if imagen.ndim == 3:
        imagen = np.mean(imagen, axis=2)
    imagen = np.asarray(imagen, dtype=np.float64)

    # La trama real ocupa regiones mas anchas que los tonos sinteticos.
    parametros = {
        "n_pares": 12,
        "radio_dc": 50,
        "separacion": 45,
        "umbral_db": float(10 * np.log10(2)),
        "metodo": "potencia",
    }
    pares = detectar_picos_periodicos(imagen, **parametros)
    sigma = 20
    mascara = mascara_notch_gaussiana(imagen.shape, pares, sigma=sigma)
    sin_recorte = aplicar_mascara_notch(imagen, mascara)
    filtrada = np.clip(sin_recorte, 0, 1)

    alto, ancho = imagen.shape
    cy, cx = alto // 2, ancho // 2
    y0, y1 = max(0, cy - 128), min(alto, cy + 128)
    x0, x1 = max(0, cx - 128), min(ancho, cx + 128)
    recorte = (slice(y0, y1), slice(x0, x1))
    # El contraste se obtiene una vez de la original, excluyendo los margenes.
    interior = imagen[alto // 10:max(alto // 10 + 1, 9 * alto // 10), ancho // 10:max(ancho // 10 + 1, 9 * ancho // 10)]
    vmin, vmax = np.percentile(interior, [1, 99])
    if vmax <= vmin:
        vmin, vmax = 0, 1

    espectro = np.abs(np.fft.fftshift(np.fft.fft2(imagen)))
    referencia = max(float(np.max(espectro)), 1e-12)
    db_antes = 20 * np.log10(np.maximum(espectro / referencia, 1e-8))
    espectro = np.abs(np.fft.fftshift(np.fft.fft2(filtrada)))
    db_despues = 20 * np.log10(np.maximum(espectro / referencia, 1e-8))

    # Mismas escalas y coordenadas antes/despues, sin suavizar el recorte.
    with plt.rc_context({"font.size": 7, "axes.titlesize": 7.5, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5}):
        fig, ejes = plt.subplots(2, 3, figsize=(17 / 2.54, 8.8 / 2.54), layout="constrained")
        try:
            for fila, (img, db, estado) in enumerate([(imagen, db_antes, "original"), (filtrada, db_despues, "filtrada")]):
                ejes[fila, 0].imshow(img, cmap="gray", vmin=vmin, vmax=vmax, interpolation="antialiased")
                ejes[fila, 0].set_title("Foto original" if fila == 0 else f"Notch: {len(pares)} pares, sigma = {sigma}")
                ejes[fila, 0].axis("off")
                ejes[fila, 1].imshow(img[recorte], cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
                ejes[fila, 1].set_title(f"Detalle central: {estado}")
                ejes[fila, 1].axis("off")
                grafico = ejes[fila, 2].imshow(db, cmap="magma", vmin=-90, vmax=0)
                ejes[fila, 2].set_title("Espectro y centros seleccionados" if fila == 0 else "Espectro tras el filtrado")
            for par in pares:
                ejes[0, 2].scatter(par[:, 1], par[:, 0], facecolors="none", edgecolors="cyan", s=14, linewidths=0.6)
            fig.colorbar(grafico, ax=ejes[:, 2], shrink=0.75, pad=0.02, label="dB respecto al maximo original")
            fig.savefig(out_dir / "caso_c_real_moire.png", dpi=400)
            fig.savefig(out_dir / "caso_c_real_moire.pdf")
        finally:
            plt.close(fig)

    # Se registran parametros, no metricas de calidad sin referencia limpia.
    mediciones = {
        "forma": [alto, ancho],
        "deteccion": parametros,
        "n_pares_detectados": len(pares),
        "pares_fila_columna": pares.tolist(),
        "sigma_bins": sigma,
        "recorte_filas": [y0, y1],
        "recorte_columnas": [x0, x1],
        "escala_gris_comun": [float(vmin), float(vmax)],
        "contraste_visual": "Percentiles 1 y 99 de la original, sin el 10% de margenes",
        "escala_espectros_db": [-90, 0],
        "cambio_rms_sin_clip": float(np.sqrt(np.mean((sin_recorte - imagen)**2))),
        "fraccion_recortada_0_1": float(np.mean((sin_recorte < 0) | (sin_recorte > 1))),
        "evaluacion": "Sin referencia limpia, no se calculan PSNR ni SSIM. RMS de cambio no mide calidad.",
    }
    (out_dir / "caso_c_real_moire.json").write_text(json.dumps(mediciones, indent=2) + "\n", encoding="utf-8")


def generar(out_dir="out"):
    """
    entrada: out_dir, directorio de salida ("out" por defecto).
    descripcion: Ejecuta DFT 2D e intercambio de fase (C.1), seguido de ruido
        periodico y filtros notch (C.2 y C.3), conservando ambos experimentos.
    salida: Figuras C.1 en out_dir y resultados notch en caso_c_notch.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    _magnitud_y_fase(out_dir)
    _intercambio_fase(out_dir)
    _generar_notch(out_dir)
    _comparar_espacial_vs_notch(out_dir)
    _caso_real_moire(out_dir)

if __name__ == "__main__":
    generar()
