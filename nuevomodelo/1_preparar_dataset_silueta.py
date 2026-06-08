"""
1_preparar_dataset_silueta.py  —  Prepara dataset de siluetas (Python 3)

Para datasets con imágenes en blanco y negro (siluetas de manos).
NO usa MediaPipe. Extrae features geométricas directamente de la imagen.

Compatible con:
  - koryakinp/fingers  (nombres: uuid_0L.png, uuid_3R.png)
  - aryarishabh/hand-gesture-recognition-dataset (carpetas 0-19)
  - Cualquier dataset de siluetas con etiqueta en nombre o carpeta

Features extraídas por imagen (total 27 valores):
  - Conteo de dedos por análisis de contorno (1)
  - Bounding box normalizado (4)
  - Momentos de Hu invariantes (7)
  - Histograma de proyecciones horizontal y vertical (10 + 5 = 15)

Uso:
  # Dataset Fingers (etiqueta en nombre de archivo)
  python 1_preparar_dataset_silueta.py --dataset train/ --modo nombre

  # Dataset con carpetas numeradas (etiqueta = nombre carpeta)
  python 1_preparar_dataset_silueta.py --dataset dataset/ --modo carpeta

  # Solo clases 0-5 (ignorar el resto)
  python 1_preparar_dataset_silueta.py --dataset train/ --modo nombre --max_clase 5
"""

import os
import re
import csv
import argparse
import numpy as np
import cv2
from tqdm import tqdm
import collections

EXTENSIONES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp"}

# Mapa para modo carpeta (ajustar según el dataset)
#MAPA_CARPETAS = {
#   str(i): i for i in range(20)   # carpetas "0" a "19" → etiqueta int
#}

MAPA_CARPETAS = {
    "0": 0, "zero": 0, "0_dedos": 0,
    "1": 1, "one":  1, "1_dedo":  1,
    "2": 2, "two":  2, "2_dedos": 2,
    "3": 3, "three":3, "3_dedos": 3,
    "4": 4, "four": 4, "4_dedos": 4,
    "5": 5, "five": 5, "5_dedos": 5,
}

# ── Extraccion de features de silueta ──────────────────────────────────────

def preprocesar(img):
    """
    Convierte imagen a binaria limpia.
    Funciona con fondos negros o blancos.
    """
    # Convertir a gris si es color
    if len(img.shape) == 3:
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gris = img.copy()

    # Umbral de Otsu: detecta automáticamente el mejor umbral
    _, binaria = cv2.threshold(gris, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Asegurar que la mano es BLANCA sobre fondo NEGRO
    # Si hay más píxeles blancos que negros, invertir
    if np.sum(binaria == 255) > np.sum(binaria == 0):
        binaria = cv2.bitwise_not(binaria)

    # Limpiar ruido pequeño
    kernel  = np.ones((3, 3), np.uint8)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN,  kernel)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)

    return binaria


def features_contorno(binaria):
    """
    Features basadas en el contorno de la mano:
    - Area normalizada
    - Perimetro normalizado
    - Relacion aspecto del bounding box
    - Extent (area objeto / area bbox)
    - Solidez (area objeto / area convex hull)
    - Numero de defectos convexos (aproxima dedos levantados)
    """
    h, w    = binaria.shape
    area_img = float(h * w)

    contornos, _ = cv2.findContours(binaria, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None

    # Tomar el contorno más grande (la mano)
    cnt = max(contornos, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area < 100:
        return None

    perimetro = cv2.arcLength(cnt, True)
    x, y, bw, bh = cv2.boundingRect(cnt)

    # Relacion aspecto
    aspecto = float(bw) / bh if bh > 0 else 0

    # Extent: cuanto del bbox ocupa el objeto
    extent = area / (bw * bh) if bw * bh > 0 else 0

    # Solidez: cuanto del convex hull ocupa el objeto
    hull       = cv2.convexHull(cnt)
    area_hull  = cv2.contourArea(hull)
    solidez    = area / area_hull if area_hull > 0 else 0

    # Defectos convexos — cada defecto profundo ≈ espacio entre dedos
    hull_idx   = cv2.convexHull(cnt, returnPoints=False)
    n_defectos = 0
    if hull_idx is not None and len(hull_idx) > 3 and len(cnt) > 3:
        try:
            defectos = cv2.convexityDefects(cnt, hull_idx)
            if defectos is not None:
                # Solo contar defectos profundos (distancia > umbral)
                umbral = 0.05 * max(bw, bh)
                n_defectos = sum(
                    1 for d in defectos
                    if d[0][3] / 256.0 > umbral
                )
        except Exception:
            pass

    return [
        area / area_img,           # area normalizada
        perimetro / (2*(h+w)),     # perimetro normalizado
        aspecto,                   # relacion aspecto
        extent,                    # extent
        solidez,                   # solidez
        float(n_defectos),         # numero de defectos (≈ dedos)
        float(bw) / w,             # ancho bbox normalizado
        float(bh) / h,             # alto bbox normalizado
    ]


def features_momentos_hu(binaria):
    """
    7 Momentos de Hu: invariantes a traslacion, escala y rotacion.
    Muy efectivos para distinguir formas.
    """
    momentos = cv2.moments(binaria)
    hu       = cv2.HuMoments(momentos).flatten()
    # Transformar a log para normalizar magnitudes muy distintas
    hu_log   = [-np.sign(v) * np.log10(abs(v) + 1e-10) for v in hu]
    return hu_log


def features_proyecciones(binaria, n_bins=10):
    """
    Histogramas de proyeccion horizontal y vertical.
    Captura la distribucion de pixeles blancos por fila y columna.
    Muy util para distinguir numero de dedos.
    """
    h, w = binaria.shape

    # Proyeccion horizontal: suma de pixeles blancos por fila
    proj_h = np.sum(binaria == 255, axis=1).astype(float)
    # Proyeccion vertical: suma de pixeles blancos por columna
    proj_v = np.sum(binaria == 255, axis=0).astype(float)

    # Reducir a n_bins usando resize (promedio por bloque)
    proj_h_bin = cv2.resize(proj_h.reshape(1, -1),
                            (n_bins, 1)).flatten()
    proj_v_bin = cv2.resize(proj_v.reshape(1, -1),
                            (n_bins, 1)).flatten()

    # Normalizar por dimension
    max_h = float(w) if w > 0 else 1.0
    max_v = float(h) if h > 0 else 1.0
    proj_h_norm = (proj_h_bin / max_h).tolist()
    proj_v_norm = (proj_v_bin / max_v).tolist()

    return proj_h_norm + proj_v_norm


def extraer_features(imagen_path):
    """
    Pipeline completo de extraccion de features para una imagen de silueta.
    Retorna lista de features o None si falla.
    """
    img = cv2.imread(imagen_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # Redimensionar a tamaño fijo para consistencia
    img = cv2.resize(img, (128, 128))

    # Preprocesar
    binaria = preprocesar(img)

    # Extraer las 3 familias de features
    f_contorno   = features_contorno(binaria)
    f_hu         = features_momentos_hu(binaria)
    f_proyeccion = features_proyecciones(binaria, n_bins=10)

    if f_contorno is None:
        return None

    # Concatenar todo: 8 + 7 + 20 = 35 features
    return f_contorno + f_hu + f_proyeccion


# ── Lectura de etiqueta según modo ──────────────────────────────────────────

def etiqueta_desde_nombre(nombre_archivo):
    """
    Extrae etiqueta del nombre del archivo.
    Formato Fingers: 'uuid_2R.png' → 2
    Busca patron _<numero><L|R> al final del nombre.
    """
    nombre_sin_ext = os.path.splitext(nombre_archivo)[0]
    match = re.search(r'_(\d+)[LlRr]$', nombre_sin_ext)
    if match:
        return int(match.group(1))
    # Intentar solo numero al final: 'imagen_3.png' → 3
    match2 = re.search(r'_(\d+)$', nombre_sin_ext)
    if match2:
        return int(match2.group(1))
    return None


def etiqueta_desde_carpeta(nombre_carpeta):
    """Extrae etiqueta del nombre de la carpeta."""
    return MAPA_CARPETAS.get(nombre_carpeta.lower())


# ── Procesamiento principal ─────────────────────────────────────────────────

def procesar_modo_nombre(carpeta_raiz, archivo_salida, max_clase=5):
    """
    Modo: etiqueta en el nombre del archivo.
    Recorre todos los archivos en la carpeta (y subcarpetas).
    """
    print("Modo: etiqueta desde NOMBRE DE ARCHIVO")
    print("Buscando imágenes en '%s'..." % carpeta_raiz)

    filas     = []
    total_ok  = 0
    total_err = 0
    skipped   = 0

    # Recolectar todos los archivos primero
    todos = []
    for raiz, _, archivos in os.walk(carpeta_raiz):
        for archivo in archivos:
            if os.path.splitext(archivo)[1].lower() in EXTENSIONES_VALIDAS:
                todos.append(os.path.join(raiz, archivo))

    print("Total archivos encontrados: %d" % len(todos))

    for ruta in tqdm(todos, desc="Extrayendo features"):
        nombre   = os.path.basename(ruta)
        etiqueta = etiqueta_desde_nombre(nombre)

        if etiqueta is None:
            skipped += 1
            continue
        if etiqueta > max_clase:
            skipped += 1
            continue

        features = extraer_features(ruta)
        if features is None:
            total_err += 1
            continue

        filas.append([etiqueta] + features)
        total_ok += 1

    return filas, total_ok, total_err, skipped


def procesar_modo_carpeta(carpeta_raiz, archivo_salida, max_clase=5):
    """
    Modo: etiqueta = nombre de carpeta.
    Cada subcarpeta es una clase.
    """
    print("Modo: etiqueta desde NOMBRE DE CARPETA")

    carpetas = [d for d in os.listdir(carpeta_raiz)
                if os.path.isdir(os.path.join(carpeta_raiz, d))]
    print("Carpetas encontradas: %s" % sorted(carpetas))

    filas     = []
    total_ok  = 0
    total_err = 0
    skipped   = 0

    for carpeta in sorted(carpetas):
        etiqueta = etiqueta_desde_carpeta(carpeta)

        if etiqueta is None or etiqueta > max_clase:
            print("  SKIP carpeta '%s'" % carpeta)
            skipped += 1
            continue

        ruta_carpeta = os.path.join(carpeta_raiz, carpeta)
        archivos = [f for f in os.listdir(ruta_carpeta)
                    if os.path.splitext(f)[1].lower() in EXTENSIONES_VALIDAS]

        print("\nProcesando '%s' (etiqueta=%d) — %d imgs"
              % (carpeta, etiqueta, len(archivos)))

        for archivo in tqdm(archivos, desc=carpeta):
            ruta = os.path.join(ruta_carpeta, archivo)
            features = extraer_features(ruta)

            if features is None:
                total_err += 1
                continue

            filas.append([etiqueta] + features)
            total_ok += 1

    return filas, total_ok, total_err, skipped


def guardar_csv(filas, archivo_salida):
    """Guarda las filas en CSV con cabecera descriptiva."""
    # Cabecera: etiqueta + nombres de features
    cabecera = ["etiqueta"]

    # Features de contorno (8)
    cabecera += ["area_norm", "perimetro_norm", "aspecto", "extent",
                 "solidez", "n_defectos", "bbox_w", "bbox_h"]

    # Momentos de Hu (7)
    cabecera += ["hu_%d" % i for i in range(7)]

    # Proyecciones (20)
    cabecera += ["proj_h_%d" % i for i in range(10)]
    cabecera += ["proj_v_%d" % i for i in range(10)]

    with open(archivo_salida, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cabecera)
        writer.writerows(filas)


# ── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Preparar dataset de siluetas (sin MediaPipe)"
    )
    parser.add_argument("--dataset",   default="train/",
                        help="Carpeta raíz del dataset")
    parser.add_argument("--salida",    default="landmarks.csv",
                        help="Archivo CSV de salida")
    parser.add_argument("--modo",      default="nombre",
                        choices=["nombre", "carpeta"],
                        help="'nombre'=etiqueta en archivo, 'carpeta'=etiqueta en carpeta")
    parser.add_argument("--max_clase", type=int, default=5,
                        help="Clase máxima a incluir (default: 5)")
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        print("ERROR: No existe '%s'" % args.dataset)
        exit(1)

    print("=" * 50)
    print("  Preparacion de Dataset de Siluetas")
    print("=" * 50)
    print("  Dataset:   %s" % args.dataset)
    print("  Salida:    %s" % args.salida)
    print("  Modo:      %s" % args.modo)
    print("  Max clase: %d" % args.max_clase)
    print("=" * 50 + "\n")

    # Procesar según modo
    if args.modo == "nombre":
        filas, ok, err, skip = procesar_modo_nombre(
            args.dataset, args.salida, args.max_clase)
    else:
        filas, ok, err, skip = procesar_modo_carpeta(
            args.dataset, args.salida, args.max_clase)

    if not filas:
        print("\nERROR: No se extrajeron features. Verifica la carpeta y el modo.")
        exit(1)

    # Guardar CSV
    guardar_csv(filas, args.salida)

    # Resumen
    print("\n" + "=" * 50)
    print("  RESUMEN")
    print("=" * 50)
    print("  Muestras guardadas: %d" % ok)
    print("  Imágenes fallidas:  %d" % err)
    print("  Archivos saltados:  %d" % skip)
    print("  Archivo:            %s" % args.salida)

    conteo = collections.Counter(f[0] for f in filas)
    print("\n  Distribucion por clase:")
    for clase in sorted(conteo.keys()):
        barra = "█" * (conteo[clase] // max(1, max(conteo.values()) // 20))
        print("    %d dedos: %5d muestras %s" % (clase, conteo[clase], barra))

    print("\nListo. Ahora ejecuta: python 2_entrenar_modelo.py")


if __name__ == "__main__":
    main()
