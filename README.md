# PSI 2-2026 - Laboratorio 1

Grupo de trabajo para el curso Procesamiento de Señales e Imágenes (13318), USACH.

## Estructura del Proyecto
- `src/psi_lab/lab1/`: Herramientas de la Parte Común y Caso C (Imágenes).
- `tests/lab1/`: Pruebas unitarias y de integración.
- `informe/`: Informe técnico breve (`lab1.pdf`).

## Instalación Local
```bash
python3 -m venv .venv
source .venv/bin/activate  

# En Windows: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -e ".[dev]"
```

## Caso C.4: fotografia real de pantalla

El experimento usa `data/imagen_moire_pantalla.jpg` (4000 x 2256 pixeles),
sin redimensionar. Si no existe, `datos.cargar_foto_moire()` lo descarga del
recurso `imagen_moire_pantalla.jpg` del Release `datos-moire-v2` de este
repositorio. El nombre nuevo evita reutilizar la cache de la foto del perro.
La imagen no se agrega a Git.

Antes de integrar este cambio, se debe publicar ese Release con la foto original
preparada en `data/imagen_moire_pantalla.jpg`. SHA256 esperado del recurso:

```text
4959b3299a0a69158e90737a5531174e264b631420106736909f54cd7b0cbae2
```

Para regenerar todas las figuras y tablas:

```bash
docker compose build
docker compose run --rm tests
docker compose run --rm lab1
```

Para ejecutar solo el caso C en el entorno local:

```bash
python -m psi_lab.lab1.experimentos.exp_caso
```

El resultado real se guarda en `out/caso_c_real_moire.png` y `.pdf`. El archivo
`out/caso_c_real_moire.json` registra los parametros, las detecciones, el recorte
y las escalas de visualizacion.

El detector mantiene su criterio original por defecto. C.4 utiliza la opcion
`metodo="potencia"`: suaviza la potencia espectral con sigma 3 bins, estima el
fondo con sigma 25 y busca maximos en vecindades de 15 bins. Prioriza
concentraciones energeticas con contraste sobre ese fondo. Se seleccionan hasta
12 pares, con radio de exclusion DC de 50 bins, separacion de 45 bins y una
relacion potencia/fondo minima de 2 (3,01 dB). Las operaciones de suavizado y
maximos locales usan `scipy.ndimage`, permitido como auxiliar del caso aplicado.
La seleccion de candidatos y conjugados, las mascaras y el filtrado son propios.

Se ensayaron rechazos gaussianos de sigma 8, 20 y 40 bins sobre esta fotografia.
Se utiliza sigma 20 para reducir la rejilla visible. Este ajuste es especifico
del experimento, no un optimo general. Un rechazo mas ancho puede eliminar
detalles legitimos, y el fondo uniforme no permite demostrar su conservacion.
No se calculan PSNR ni SSIM sin referencia limpia.

Los paneles antes/despues comparten contraste (percentiles 1 y 99 de la original,
excluyendo el 10% de margenes), coordenadas y escala espectral. El contraste
solo afecta a las figuras. El recorte central, de hasta 256 x 256 pixeles, se
muestra sin interpolacion suavizante. La imagen completa es una vista reducida,
por lo que la trama debe evaluarse en el recorte.

Las pruebas usan exclusivamente imagenes sinteticas y simulan las descargas,
sin consultar el Release ni necesitar red.
