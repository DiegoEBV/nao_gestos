
"""
servidor2.py  —  Servidor de deteccion de gestos (Python 3.11)
Recibe frames del NAO, cuenta dedos con modelo CNN entrenado y retorna la accion.

Requisitos:
    pip install tensorflow flask opencv-python numpy

Uso:
    python servidor2.py
    python servidor2.py --puerto 5000 --debug
"""

import base64
import argparse
import numpy as np
import cv2
from flask import Flask, request, jsonify
import tensorflow as tf
import mediapipe as mp

app = Flask(__name__)

# ── Mapa de dedos → accion 
MAPA_ACCIONES = {
    0: "ninguna",
    1: "mover_brazos",
    2: "caminar",
    3: "decir_frase",
    4: "ninguna",
    5: "ninguna",
}

# ── MediaPipe setup 

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

# Cargar el modelo entrenado
print("Cargando modelo...")
modelo = tf.keras.Sequential([
    tf.keras.layers.Conv2D(
        32,
        (3,3),
        activation="relu",
        input_shape=(128,128,3)
    ),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Conv2D(
        64,
        (3,3),
        activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Conv2D(
        128,
        (3,3),
        activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(
        6,
        activation="softmax"
    )
])
modelo.load_weights(
    "pesos_dedos.weights.h5"
)
print("Modelo cargado.")

# funcion - recortar mano
def recortar_mano(frame):
    """
    Usa MediaPipe para localizar la mano
    y devuelve únicamente el recorte.
    """

    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )
    resultado = hands.process(frame_rgb)

    if not resultado.multi_hand_landmarks:
        return None
    hand_landmarks = resultado.multi_hand_landmarks[0]

    h, w, _ = frame.shape
    xs = []
    ys = []

    for lm in hand_landmarks.landmark:
        xs.append(int(lm.x * w))
        ys.append(int(lm.y * h))

    xmin = min(xs)
    xmax = max(xs)
    ymin = min(ys)
    ymax = max(ys)

    margen = 30

    xmin = max(0, xmin - margen)
    ymin = max(0, ymin - margen)
    xmax = min(w, xmax + margen)
    ymax = min(h, ymax + margen)

    mano = frame[ymin:ymax, xmin:xmax]

    if mano.size == 0:
        return None
    return mano


# funcion de prediccion
def predecir_dedos(frame):
    """
    Recibe imagen OpenCV BGR
    Retorna numero de dedos (0-5)
    """

    img = cv2.resize(
        frame,
        (128, 128)
    )
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(
        img,
        axis=0
    )
    pred = modelo.predict(
        img,
        verbose=0
    )

    dedos = int(np.argmax(pred))
    return dedos


# --- Procesamiento de imagenes
def procesar_imagen(imagen_bytes, es_bgr=True):
    """
    Decodifica la imagen y procesa con el modelo.

    Parametros:
        imagen_bytes: bytes crudos de la imagen
        es_bgr:       True si viene del NAO (BGR), False si es RGB

    Retorna: (dedos, accion) o (0, "ninguna") si no detecta mano
    """
    # Decodificar bytes → numpy array → imagen
    np_arr = np.frombuffer(imagen_bytes, dtype=np.uint8)
    frame  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        # imdecode falla con imagenes crudas (raw de NAO sin header JPEG)
        # Intentar como array raw
        try:
            frame = np.frombuffer(imagen_bytes, dtype=np.uint8).reshape((240, 320, 3))
        except Exception:
            return 0, "ninguna"
        
    mano = recortar_mano(frame)
    if mano is None:
        return 0, "ninguna"

    dedos = predecir_dedos(mano)

    accion = MAPA_ACCIONES.get(
        dedos,
        "ninguna"
    )

    return dedos, accion


# ── Endpoints Flask 

@app.route("/ping", methods=["GET"])
def ping():
    """Endpoint de verificacion de estado."""
    return jsonify({
        "status":  "ok",
        "version": "1.0",
        "modelo":  "mediapipe-hands"
    })


@app.route("/detectar", methods=["POST"])
def detectar():
    """
    Endpoint principal.
    Recibe: JSON con campo 'imagen' (base64) y 'formato' (bgr/rgb)
    Retorna: JSON con 'dedos' y 'accion'
    """
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "JSON invalido"}), 400

    if "imagen" not in data:
        return jsonify({"error": "Falta campo 'imagen'"}), 400

    try:
        imagen_bytes = base64.b64decode(data["imagen"])
    except Exception as e:
        return jsonify({"error": "Base64 invalido: %s" % str(e)}), 400

    es_bgr = (data.get("formato", "bgr") == "bgr")

    dedos, accion = procesar_imagen(imagen_bytes, es_bgr=es_bgr)

    return jsonify({
        "dedos":  dedos,
        "accion": accion
    })


# ── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Servidor de deteccion de gestos")
    parser.add_argument("--host",   default="0.0.0.0",  help="Host a escuchar")
    parser.add_argument("--puerto", type=int, default=5000, help="Puerto")
    parser.add_argument("--debug",  action="store_true", help="Modo debug Flask")
    args = parser.parse_args()

    print("=" * 50)
    print("  Servidor Deteccion de Gestos")
    print("=" * 50)
    print("  Host:    %s" % args.host)
    print("  Puerto:  %d" % args.puerto)
    print("  Modelo:  MediaPipe Hands")
    print("=" * 50)
    print("\nEsperando frames del NAO...\n")

    app.run(host=args.host, port=args.puerto, debug=args.debug)


if __name__ == "__main__":
    main()
