"""
servidor_deteccion_ml.py  —  Servidor con modelo entrenado en siluetas (Python 3)

Usa las MISMAS features que 1_preparar_dataset_silueta.py:
  - Features de contorno (8)
  - Momentos de Hu (7)
  - Proyecciones horizontal/vertical (20)
  Total: 35 features

Uso:
    python servidor_deteccion_ml.py --modelo modelos/modelo.pkl
"""

import base64
import argparse
import os
import json
import numpy as np
import cv2
import joblib
from flask import Flask, request, jsonify

app    = Flask(__name__)
modelo = None

MAPA_ACCIONES = {
    0: "ninguna",
    1: "mover_brazos",
    2: "caminar",
    3: "decir_frase",
    4: "ninguna",
    5: "ninguna",
}


# ── Features de silueta (identicas a 1_preparar_dataset_silueta.py) ─────────
# CRITICO: deben ser exactamente iguales a las usadas en entrenamiento

def preprocesar(img):
    """Convierte imagen a binaria limpia."""
    if len(img.shape) == 3:
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gris = img.copy()

    _, binaria = cv2.threshold(gris, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Asegurar mano BLANCA sobre fondo NEGRO
    if np.sum(binaria == 255) > np.sum(binaria == 0):
        binaria = cv2.bitwise_not(binaria)

    kernel  = np.ones((3, 3), np.uint8)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN,  kernel)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)
    return binaria


def features_contorno(binaria):
    """8 features basadas en contorno y forma."""
    h, w     = binaria.shape
    area_img = float(h * w)

    contornos, _ = cv2.findContours(binaria, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None

    cnt  = max(contornos, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area < 100:
        return None

    perimetro    = cv2.arcLength(cnt, True)
    x, y, bw, bh = cv2.boundingRect(cnt)
    aspecto      = float(bw) / bh if bh > 0 else 0
    extent       = area / (bw * bh) if bw * bh > 0 else 0
    hull         = cv2.convexHull(cnt)
    area_hull    = cv2.contourArea(hull)
    solidez      = area / area_hull if area_hull > 0 else 0

    n_defectos = 0
    hull_idx   = cv2.convexHull(cnt, returnPoints=False)
    if hull_idx is not None and len(hull_idx) > 3 and len(cnt) > 3:
        try:
            defectos = cv2.convexityDefects(cnt, hull_idx)
            if defectos is not None:
                umbral     = 0.05 * max(bw, bh)
                n_defectos = sum(
                    1 for d in defectos
                    if d[0][3] / 256.0 > umbral
                )
        except Exception:
            pass

    return [
        area / area_img,
        perimetro / (2 * (h + w)),
        aspecto,
        extent,
        solidez,
        float(n_defectos),
        float(bw) / w,
        float(bh) / h,
    ]


def features_momentos_hu(binaria):
    """7 Momentos de Hu invariantes a rotacion y escala."""
    momentos = cv2.moments(binaria)
    hu       = cv2.HuMoments(momentos).flatten()
    return [-np.sign(v) * np.log10(abs(v) + 1e-10) for v in hu]


def features_proyecciones(binaria, n_bins=10):
    """20 features de proyeccion horizontal y vertical."""
    h, w    = binaria.shape
    proj_h  = np.sum(binaria == 255, axis=1).astype(float)
    proj_v  = np.sum(binaria == 255, axis=0).astype(float)

    proj_h_bin  = cv2.resize(proj_h.reshape(1, -1), (n_bins, 1)).flatten()
    proj_v_bin  = cv2.resize(proj_v.reshape(1, -1), (n_bins, 1)).flatten()

    max_h = float(w) if w > 0 else 1.0
    max_v = float(h) if h > 0 else 1.0

    return (proj_h_bin / max_h).tolist() + (proj_v_bin / max_v).tolist()


def extraer_features_imagen(frame_bgr):
    """
    Pipeline completo: imagen BGR → 35 features.
    Igual que en entrenamiento.
    """
    # Convertir a gris y redimensionar igual que en entrenamiento
    gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gris = cv2.resize(gris, (128, 128))

    binaria      = preprocesar(gris)
    f_contorno   = features_contorno(binaria)
    f_hu         = features_momentos_hu(binaria)
    f_proyeccion = features_proyecciones(binaria, n_bins=10)

    if f_contorno is None:
        return None

    return f_contorno + f_hu + f_proyeccion   # 35 valores


# ── Prediccion ───────────────────────────────────────────────────────────────

def predecir(imagen_bytes, es_bgr=True):
    """
    Decodifica imagen, extrae features y predice con el modelo.
    Retorna: (dedos, accion, confianza)
    """
    # Decodificar bytes → frame
    np_arr = np.frombuffer(imagen_bytes, dtype=np.uint8)
    frame  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        # Intentar como raw BGR de NAO (sin header JPEG)
        try:
            frame = np.frombuffer(imagen_bytes,
                                  dtype=np.uint8).reshape((240, 320, 3))
        except Exception:
            return 0, "ninguna", 0.0

    # Si viene en RGB convertir a BGR para OpenCV
    if not es_bgr:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    features = extraer_features_imagen(frame)
    if features is None:
        return 0, "ninguna", 0.0

    X         = np.array(features).reshape(1, -1)
    dedos     = int(modelo.predict(X)[0])
    proba     = modelo.predict_proba(X)[0]
    confianza = float(proba[dedos])
    accion    = MAPA_ACCIONES.get(dedos, "ninguna")

    # Umbral de confianza minimo
    if confianza < 0.60:
        return dedos, "ninguna", confianza

    return dedos, accion, confianza


# ── Endpoints Flask ──────────────────────────────────────────────────────────

@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({
        "status":  "ok",
        "version": "2.0-silueta",
        "modelo":  "sklearn",
        "features": 35
    })


@app.route("/detectar", methods=["POST"])
def detectar():
    data = request.get_json(silent=True)
    if not data or "imagen" not in data:
        return jsonify({"error": "Falta campo imagen"}), 400

    try:
        imagen_bytes = base64.b64decode(data["imagen"])
    except Exception:
        return jsonify({"error": "Base64 invalido"}), 400

    es_bgr = (data.get("formato", "bgr") == "bgr")
    dedos, accion, confianza = predecir(imagen_bytes, es_bgr)

    return jsonify({
        "dedos":     dedos,
        "accion":    accion,
        "confianza": round(confianza, 3)
    })


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    global modelo

    parser = argparse.ArgumentParser(
        description="Servidor de deteccion con modelo de siluetas"
    )
    parser.add_argument("--modelo",  default="modelos/modelo.pkl",
                        help="Ruta al modelo .pkl")
    parser.add_argument("--host",    default="0.0.0.0")
    parser.add_argument("--puerto",  type=int, default=5000)
    args = parser.parse_args()

    if not os.path.exists(args.modelo):
        print("ERROR: No se encontro el modelo en '%s'" % args.modelo)
        print("Ejecuta primero:")
        print("  python 1_preparar_dataset_silueta.py")
        print("  python 2_entrenar_modelo.py")
        exit(1)

    print("Cargando modelo desde '%s'..." % args.modelo)
    modelo = joblib.load(args.modelo)
    print("Modelo cargado OK.")

    # Mostrar info si existe
    info_path = args.modelo.replace(".pkl", "_info.json")
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        print("  Tipo:     %s" % info.get("modelo_elegido", "?"))
        print("  Accuracy: %.1f%%" % (info.get("accuracy", 0) * 100))

    print("\n" + "=" * 50)
    print("  Servidor listo en %s:%d" % (args.host, args.puerto))
    print("  Features: 35 (contorno + Hu + proyecciones)")
    print("  Sin MediaPipe — funciona con siluetas")
    print("=" * 50 + "\n")

    app.run(host=args.host, port=args.puerto)


if __name__ == "__main__":
    main()
