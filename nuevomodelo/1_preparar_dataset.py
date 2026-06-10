"""
1_preparar_dataset.py  —  Descarga y prepara el dataset de Kaggle (Python 3)

Dataset usado: Hand Gesture Recognition Dataset (imágenes por carpeta)
URL: https://www.kaggle.com/datasets/aryarishabh/hand-gesture-recognition-dataset

El script:
  1. Lee las imágenes organizadas por carpeta (cada carpeta = un gesto)
  2. Aplica MediaPipe para extraer los 21 landmarks de cada imagen
  3. Normaliza las coordenadas respecto a la muñeca
  4. Guarda todo en un CSV listo para entrenar

Estructura esperada del dataset:
  dataset/
    0_dedos/   ← carpeta con imágenes de 0 dedos levantados
    1_dedo/
    2_dedos/
    3_dedos/
    4_dedos/
    5_dedos/

Instalación:
    pip install mediapipe opencv-python pandas numpy tqdm kaggle

Para descargar con Kaggle CLI:
    kaggle datasets download -d aryarishabh/hand-gesture-recognition-dataset
    unzip hand-gesture-recognition-dataset.zip -d dataset/
"""

import os
import csv
import argparse
import numpy as np
import cv2
import mediapipe as mp
from tqdm import tqdm

# ── Configuracion ───────────────────────────────────────────────────────────

# Mapa de nombre de carpeta → etiqueta numerica
# Ajusta los nombres de carpeta según el dataset que descargues
MAPA_ETIQUETAS = {
    "0": 0, "zero": 0, "0_dedos": 0,
    "1": 1, "one":  1, "1_dedo":  1,
    "2": 2, "two":  2, "2_dedos": 2,
    "3": 3, "three":3, "3_dedos": 3,
    "4": 4, "four": 4, "4_dedos": 4,
    "5": 5, "five": 5, "5_dedos": 5,
}

EXTENSIONES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp"}

# ── MediaPipe ───────────────────────────────────────────────────────────────

mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(
    static_image_mode=True,          # True para procesar imágenes estáticas
    max_num_hands=1,
    min_detection_confidence=0.5
)


def extraer_landmarks(imagen_path):
    """
    Extrae y normaliza los 21 landmarks de una imagen.

    Normalizacion:
      - Mover la muñeca (punto 0) al origen (0,0)
      - Dividir por la distancia máxima para escalar entre 0 y 1
      - Esto hace el modelo invariante a posición y tamaño de mano

    Retorna: lista de 63 valores (21 puntos × x,y,z) o None si no detecta mano
    """
    img = cv2.imread(imagen_path)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resultado = hands.process(img_rgb)

    if not resultado.multi_hand_landmarks:
        return None

    lm = resultado.multi_hand_landmarks[0].landmark

    # Extraer coordenadas crudas
    coords = [(p.x, p.y, p.z) for p in lm]

    # Normalizar: restar posicion de la muñeca (punto 0)
    muñeca_x, muñeca_y, muñeca_z = coords[0]
    coords_norm = [(x - muñeca_x, y - muñeca_y, z - muñeca_z)
                   for x, y, z in coords]

    # Escalar: dividir por el valor absoluto maximo
    todos_valores = [v for punto in coords_norm for v in punto]
    max_val = max(abs(v) for v in todos_valores)
    if max_val == 0:
        return None

    coords_scaled = [(x/max_val, y/max_val, z/max_val)
                     for x, y, z in coords_norm]

    # Aplanar a lista de 63 valores
    return [v for punto in coords_scaled for v in punto]


def procesar_dataset(carpeta_dataset, archivo_salida):
    """
    Recorre todas las carpetas del dataset, extrae landmarks y guarda CSV.
    """
    # Detectar carpetas disponibles
    carpetas = [d for d in os.listdir(carpeta_dataset)
                if os.path.isdir(os.path.join(carpeta_dataset, d))]
    print("Carpetas encontradas: %s" % carpetas)

    filas     = []
    total_ok  = 0
    total_err = 0

    for carpeta in sorted(carpetas):
        # Buscar etiqueta numerica
        etiqueta = MAPA_ETIQUETAS.get(carpeta.lower())
        if etiqueta is None:
            print("  SKIP: carpeta '%s' no tiene etiqueta definida." % carpeta)
            continue

        ruta_carpeta = os.path.join(carpeta_dataset, carpeta)
        archivos = [f for f in os.listdir(ruta_carpeta)
                    if os.path.splitext(f)[1].lower() in EXTENSIONES_VALIDAS]

        print("\nProcesando '%s' (etiqueta=%d) — %d imágenes..."
              % (carpeta, etiqueta, len(archivos)))

        for archivo in tqdm(archivos, desc=carpeta):
            ruta_img = os.path.join(ruta_carpeta, archivo)
            landmarks = extraer_landmarks(ruta_img)

            if landmarks is None:
                total_err += 1
                continue

            # Fila: [etiqueta, x0, y0, z0, x1, y1, z1, ..., x20, y20, z20]
            filas.append([etiqueta] + landmarks)
            total_ok += 1

    # Guardar CSV
    print("\nGuardando %d muestras en '%s'..." % (total_ok, archivo_salida))
    cabecera = ["etiqueta"]
    for i in range(21):
        cabecera += ["x%d" % i, "y%d" % i, "z%d" % i]

    with open(archivo_salida, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cabecera)
        writer.writerows(filas)

    print("\n=== Resumen ===")
    print("  Muestras guardadas: %d" % total_ok)
    print("  Imágenes sin mano:  %d" % total_err)
    print("  Tasa de detección:  %.1f%%" % (100*total_ok/(total_ok+total_err+1)))
    print("  Archivo:            %s" % archivo_salida)

    # Mostrar distribucion por clase
    import collections
    conteo = collections.Counter(fila[0] for fila in filas)
    print("\n  Distribución por clase:")
    for clase in sorted(conteo.keys()):
        print("    %d dedos: %d muestras" % (clase, conteo[clase]))


# ── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preparar dataset de landmarks")
    parser.add_argument("--dataset",  default="dataset/",
                        help="Carpeta raíz del dataset (default: dataset/)")
    parser.add_argument("--salida",   default="landmarks.csv",
                        help="Archivo CSV de salida (default: landmarks.csv)")
    args = parser.parse_args()

    if not os.path.isdir(args.dataset):
        print("ERROR: No existe la carpeta '%s'" % args.dataset)
        print("Descarga el dataset primero:")
        print("  kaggle datasets download -d aryarishabh/hand-gesture-recognition-dataset")
        print("  unzip hand-gesture-recognition-dataset.zip -d dataset/")
        exit(1)

    procesar_dataset(args.dataset, args.salida)
