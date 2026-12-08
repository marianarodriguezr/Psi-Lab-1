"""Muestreo exp"""

from pathlib import Path

import matplotlib.pyplot as plt

from psi_lab.lab1.muestreo import generar_zone_plate, reducir_imagen

"""
Experimento del Caso C.5:
Comparacion del aliasing espacial con y sin filtro FIR.
"""

def generar(out_dir="out"):
    """Genera las figuras del experimento de aliasing espacial."""

    # Definir la carpeta donde se guardaran las imagenes.
    carpeta = Path(out_dir)

    # Crear la carpeta de salida si no existe.
    carpeta.mkdir(parents=True, exist_ok=True)

    # Generar una Zone Plate de 512 x 512 pixeles.
    original = generar_zone_plate(n=512)

    # Reducir por un factor de 2 sin filtro.
    sin_filtro_2 = reducir_imagen(
        original, factor=2, antialias=False
    )

    # Reducir por un factor de 2 utilizando filtro FIR.
    con_filtro_2 = reducir_imagen(
        original, factor=2, antialias=True
    )

    # Reducir por un factor de 4 sin filtro.
    sin_filtro_4 = reducir_imagen(
        original, factor=4, antialias=False
    )

    # Reducir por un factor de 4 utilizando filtro FIR.
    con_filtro_4 = reducir_imagen(
        original, factor=4, antialias=True
    )

    # Organizar las imagenes y sus titulos.
    imagenes = [
        (original, "Original\n512 x 512"),
        (sin_filtro_2, "Sin filtro x2\n256 x 256"),
        (con_filtro_2, "Con FIR x2\n256 x 256"),
        (sin_filtro_4, "Sin filtro x4\n128 x 128"),
        (con_filtro_4, "Con FIR x4\n128 x 128"),
    ]

    # Crear una figura con cinco graficos.
    fig, ejes = plt.subplots(1, 5, figsize=(18, 4))

    # Recorrer cada imagen y el eje donde sera mostrada.
    for eje, (imagen, titulo) in zip(
        ejes, imagenes, strict=True
    ):

        # Mostrar la imagen en escala de grises.
        eje.imshow(
            imagen,
            cmap="gray",
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )

        # Agregar el titulo correspondiente.
        eje.set_title(titulo)

        # Ocultar los ejes numericos.
        eje.axis("off")

    # Ajustar los espacios entre las imagenes.
    fig.tight_layout()

    # Guardar la figura dentro de la carpeta out.
    fig.savefig(
        carpeta / "caso_c_aliasing_zone_plate.png",
        dpi=180,
        bbox_inches="tight",
    )

    # Cerrar la figura para liberar memoria.
    plt.close(fig)


# Ejecutar el experimento al llamar directamente este modulo.
if __name__ == "__main__":
    generar()