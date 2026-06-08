"""
servidor_deteccion_ml.py  —  Servidor con modelo entrenado (Python 3)

Reemplaza la lógica hardcoded de contar dedos por el modelo .pkl entrenado.
Todo lo demás (Flask, base64, endpoints) queda igual.

Uso:
    python servidor_deteccion_ml.py --modelo modelos/modelo.pkl
"""

import base64
import argparse
import numpy as np
import cv2
import mediapipe as mp
import joblib
from flask import Flask, request, jsonify

app    = Flask(__name__)
modelo = None   # se carga al iniciar

mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.70,
    min_tracking_confidence=0.60
)

MAPA_ACCIONES = {
    0: "ninguna",
    1: "mover_brazos",
    2: "caminar",
    3: "decir_frase",
    4: "ninguna",
    5: "ninguna",
}


# ── Extraccion de features (igual que en entrenamiento) ─────────────────────

def extraer_features(landmarks):
    """
    Normaliza los 21 landmarks igual que en 1_preparar_dataset.py.
    CRITICO: debe ser identica a la normalizacion usada al entrenar.
    """
    coords = [(p.x, p.y, p.z) for p in landmarks]

    # Restar muñeca
    mx, my, mz = coords[0]
    coords_norm = [(x - mx, y - my, z - mz) for x, y, z in coords]

    # Escalar
    todos = [v for punto in coords_norm for v in punto]
    max_v = max(abs(v) for v in todos)
    if max_v == 0:
        return None

    coords_scaled = [(x/max_v, y/max_v, z/max_v) for x, y, z in coords_norm]

    # Aplanar → 63 valores
    return [v for punto in coords_scaled for v in punto]


def predecir(imagen_bytes, es_bgr=True):
    """
    Extrae landmarks y usa el modelo entrenado para predecir dedos.
    Retorna: (dedos, accion, confianza)
    """
    np_arr = np.frombuffer(imagen_bytes, dtype=np.uint8)
    frame  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        try:
            frame = np.frombuffer(imagen_bytes, dtype=np.uint8).reshape((240, 320, 3))
        except Exception:
            return 0, "ninguna", 0.0

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB if es_bgr else cv2.COLOR_RGB2RGB)
    resultado = hands.process(frame_rgb)

    if not resultado.multi_hand_landmarks:
        return 0, "ninguna", 0.0

    features = extraer_features(resultado.multi_hand_landmarks[0].landmark)
    if features is None:
        return 0, "ninguna", 0.0

    X = np.array(features).reshape(1, -1)

    # Prediccion con confianza
    dedos     = int(modelo.predict(X)[0])
    proba     = modelo.predict_proba(X)[0]
    confianza = float(proba[dedos])
    accion    = MAPA_ACCIONES.get(dedos, "ninguna")

    # Umbral de confianza: si el modelo no está seguro, ignorar
    if confianza < 0.60:
        return dedos, "ninguna", confianza

    return dedos, accion, confianza


# ── Endpoints ───────────────────────────────────────────────────────────────

@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"status": "ok", "version": "2.0-ml", "modelo": "sklearn"})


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


# ── Entry point ─────────────────────────────────────────────────────────────

def main():
    global modelo

    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo",  default="modelos/modelo.pkl")
    parser.add_argument("--host",    default="0.0.0.0")
    parser.add_argument("--puerto",  type=int, default=5000)
    args = parser.parse_args()

    if not __import__("os").path.exists(args.modelo):
        print("ERROR: No se encontró el modelo en '%s'" % args.modelo)
        print("Ejecuta primero: python 2_entrenar_modelo.py")
        exit(1)

    print("Cargando modelo desde '%s'..." % args.modelo)
    modelo = joblib.load(args.modelo)
    print("Modelo cargado OK.")

    # Mostrar info del modelo si existe
    info_path = args.modelo.replace(".pkl", "_info.json")
    if __import__("os").path.exists(info_path):
        import json
        with open(info_path) as f:
            info = json.load(f)
        print("  Tipo:     %s" % info.get("modelo_elegido", "?"))
        print("  Accuracy: %.1f%%" % (info.get("accuracy", 0) * 100))

    print("\nServidor escuchando en %s:%d\n" % (args.host, args.puerto))
    app.run(host=args.host, port=args.puerto)


if __name__ == "__main__":
    main()
