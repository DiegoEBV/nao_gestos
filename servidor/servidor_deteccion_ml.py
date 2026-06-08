"""
servidor_deteccion_ml.py  —  Servidor con modelo entrenado (Python 3)

Usa MediaPipe para extraer landmarks con la MISMA normalizacion
que grabar_dataset.py — garantiza que el modelo predice correctamente.

Pipeline:
  imagen BGR → MediaPipe → 21 landmarks → normalizar → 63 features → modelo.pkl

Uso:
    python servidor_deteccion_ml.py --modelo modelos/modelo.pkl
"""

import base64
import argparse
import os
import json
import numpy as np
import cv2
import mediapipe as mp
import joblib
from flask import Flask, request, jsonify
from threading import Lock
from queue import Queue, Empty

app    = Flask(__name__)
modelo = None
lock   = Lock()

# Cola para procesar siempre el frame mas reciente
cola_frames  = Queue(maxsize=1)
ultimo_result = {"dedos": 0, "accion": "ninguna", "confianza": 0.0}

# ── MediaPipe ────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.70,
    min_tracking_confidence=0.60
)

# ── Mapa de clases → accion ──────────────────────────────────────────────────
MAPA_ACCIONES = {
    0: "ninguna",
    1: "mover_brazos",
    2: "caminar",
    3: "decir_frase",
    4: "ninguna",
    5: "ninguna",
}


# ── Normalizacion IDENTICA a grabar_dataset.py ───────────────────────────────

def normalizar_landmarks(landmarks):
    """
    Normaliza los 21 landmarks de MediaPipe.
    DEBE ser identica a grabar_dataset.py o el modelo predice mal.

    Pasos:
      1. Extraer coordenadas (x, y, z) de cada punto
      2. Restar la posicion de la muneca (punto 0) → origen en muneca
      3. Dividir por el valor absoluto maximo → escala entre -1 y 1
      4. Aplanar a lista de 63 valores: [x0,y0,z0, x1,y1,z1, ...]

    Retorna: lista de 63 floats o None si falla
    """
    coords = [(p.x, p.y, p.z) for p in landmarks]

    # Paso 1: restar muneca (punto 0)
    mx, my, mz  = coords[0]
    coords_norm = [(x - mx, y - my, z - mz) for x, y, z in coords]

    # Paso 2: escalar por maximo absoluto
    todos = [v for punto in coords_norm for v in punto]
    max_v = max(abs(v) for v in todos)
    if max_v == 0:
        return None

    coords_scaled = [(x/max_v, y/max_v, z/max_v) for x, y, z in coords_norm]

    # Paso 3: aplanar → [x0,y0,z0, x1,y1,z1, ..., x20,y20,z20]
    return [v for punto in coords_scaled for v in punto]


# ── Prediccion ───────────────────────────────────────────────────────────────

def predecir_frame(imagen_bytes, es_bgr=True):
    """
    Procesa un frame y retorna (dedos, accion, confianza).
    """
    # Decodificar imagen
    np_arr = np.frombuffer(imagen_bytes, dtype=np.uint8)
    frame  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        # Intentar como raw BGR del NAO (sin header JPEG)
        try:
            frame = np.frombuffer(imagen_bytes,
                                  dtype=np.uint8).reshape((240, 320, 3))
        except Exception:
            return 0, "ninguna", 0.0

    # Convertir a RGB para MediaPipe
    frame_rgb = cv2.cvtColor(frame,
                             cv2.COLOR_BGR2RGB if es_bgr
                             else cv2.COLOR_RGB2RGB)

    resultado = hands.process(frame_rgb)

    if not resultado.multi_hand_landmarks:
        return 0, "ninguna", 0.0

    # Normalizar landmarks — igual que grabar_dataset.py
    features = normalizar_landmarks(
        resultado.multi_hand_landmarks[0].landmark
    )
    if features is None:
        return 0, "ninguna", 0.0

    # Predecir con el modelo entrenado
    X         = np.array(features).reshape(1, -1)
    dedos     = int(modelo.predict(X)[0])
    proba     = modelo.predict_proba(X)[0]
    confianza = float(proba[dedos])
    accion    = MAPA_ACCIONES.get(dedos, "ninguna")

    # Solo ejecutar si la confianza es suficiente
    if confianza < 0.60:
        return dedos, "ninguna", confianza

    return dedos, accion, confianza


# ── Worker en hilo separado ──────────────────────────────────────────────────

def worker_deteccion():
    """
    Procesa frames en segundo plano.
    Siempre toma el frame mas reciente de la cola.
    """
    global ultimo_result
    while True:
        try:
            imagen_bytes, es_bgr = cola_frames.get(timeout=1)
            dedos, accion, conf  = predecir_frame(imagen_bytes, es_bgr)
            with lock:
                ultimo_result = {
                    "dedos":     dedos,
                    "accion":    accion,
                    "confianza": round(conf, 3)
                }
        except Empty:
            continue
        except Exception as e:
            print("[Worker] Error: %s" % str(e))


# ── Endpoints Flask ──────────────────────────────────────────────────────────

@app.route("/ping", methods=["GET"])
def ping():
    return {"status": "ok", "version": "3.0-landmarks", "features": 63}


@app.route("/detectar", methods=["POST"])
def detectar():
    data = request.get_json(silent=True)
    if not data or "imagen" not in data:
        return {"error": "Falta campo imagen"}, 400

    try:
        imagen_bytes = base64.b64decode(data["imagen"])
    except Exception:
        return {"error": "Base64 invalido"}, 400

    es_bgr = (data.get("formato", "bgr") == "bgr")

    # Poner frame en cola (descarta el anterior si la cola esta llena)
    if cola_frames.full():
        try:
            cola_frames.get_nowait()
        except Empty:
            pass
    cola_frames.put((imagen_bytes, es_bgr))

    # Retornar el ultimo resultado conocido sin bloquear
    with lock:
        return ultimo_result.copy()


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    global modelo

    parser = argparse.ArgumentParser(
        description="Servidor de deteccion con landmarks MediaPipe"
    )
    parser.add_argument("--modelo",  default="modelos/modelo.pkl")
    parser.add_argument("--host",    default="0.0.0.0")
    parser.add_argument("--puerto",  type=int, default=5000)
    args = parser.parse_args()

    # Cargar modelo
    if not os.path.exists(args.modelo):
        print("ERROR: No existe '%s'" % args.modelo)
        print("Entrena primero con: py -3.11 2_entrenar_modelo.py")
        exit(1)

    print("Cargando modelo desde '%s'..." % args.modelo)
    modelo = joblib.load(args.modelo)
    print("Modelo cargado OK.")

    # Mostrar info del modelo
    info_path = args.modelo.replace(".pkl", "_info.json")
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        print("  Tipo:        %s" % info.get("modelo_elegido", "?"))
        acc = info.get("accuracy_cv", info.get("accuracy", 0))
        std = info.get("std_cv", 0)
        print("  CV Accuracy: %.1f%% ± %.1f%%" % (acc*100, std*100))
        print("  Clases:      %s" % list(info.get("clases", {}).values()))

    # Advertir si faltan clases para el NAO
    clases_nao = {1: "mover_brazos", 2: "caminar", 3: "decir_frase"}
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        clases_modelo = [int(k) for k in info.get("clases", {}).keys()]
        for cls, accion in clases_nao.items():
            if cls not in clases_modelo:
                print("  WARN: clase %d (%s) no esta en el modelo" % (cls, accion))

    # Iniciar worker en hilo separado
    import threading
    hilo = threading.Thread(target=worker_deteccion, daemon=True)
    hilo.start()
    print("Worker de deteccion iniciado.")

    print("\n" + "=" * 50)
    print("  Servidor listo en %s:%d" % (args.host, args.puerto))
    print("  Normalizacion: MediaPipe landmarks (63 features)")
    print("  Identica a grabar_dataset.py")
    print("=" * 50 + "\n")

    app.run(host=args.host, port=args.puerto)


if __name__ == "__main__":
    main()
