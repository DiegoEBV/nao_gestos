"""
servidor_deteccion.py - Servidor de deteccion de gestos (Python 3)
Recibe frames del NAO, cuenta dedos con MediaPipe Tasks y retorna la accion.

Requisitos:
    pip install flask mediapipe opencv-python numpy

Uso:
    python servidor_deteccion.py
    python servidor_deteccion.py --puerto 5000 --debug
    python servidor_deteccion.py --modelo modelos/hand_landmarker.task
"""

import argparse
import base64
import os
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, jsonify, request

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

app = Flask(__name__)

DIR_ACTUAL = os.path.dirname(os.path.abspath(__file__))
MODELO_DEFAULT = os.path.join(DIR_ACTUAL, "modelos", "hand_landmarker.task")

landmarker = None
landmarker_lock = threading.Lock()
ultimo_timestamp_ms = 0

MAPA_ACCIONES = {
    0: "ninguna",
    1: "mover_brazos",
    2: "caminar",
    3: "decir_frase",
    4: "ninguna",
    5: "ninguna",
}

DEDOS_LANDMARKS = {
    "indice": {"tip": 8, "pip": 6},
    "medio": {"tip": 12, "pip": 10},
    "anular": {"tip": 16, "pip": 14},
    "menique": {"tip": 20, "pip": 18},
}

PULGAR_TIP = 4
PULGAR_IP = 3


def crear_landmarker(modelo_path):
    """Crea el detector con la API nueva de MediaPipe Tasks."""
    if not os.path.exists(modelo_path):
        raise RuntimeError(
            "No existe el modelo: %s. Descarga hand_landmarker.task y colocalo ahi."
            % modelo_path
        )

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=modelo_path),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.70,
        min_hand_presence_confidence=0.60,
        min_tracking_confidence=0.60,
    )
    return HandLandmarker.create_from_options(options)


def siguiente_timestamp_ms():
    """MediaPipe VIDEO exige timestamps crecientes."""
    global ultimo_timestamp_ms
    ahora = int(time.time() * 1000)
    if ahora <= ultimo_timestamp_ms:
        ahora = ultimo_timestamp_ms + 1
    ultimo_timestamp_ms = ahora
    return ahora


def contar_dedos(landmarks, handedness="Right"):
    """
    Cuenta los dedos levantados dados los landmarks de MediaPipe Tasks.

    Retorna: int (0-5)
    """
    conteo = 0

    for pts in DEDOS_LANDMARKS.values():
        tip = landmarks[pts["tip"]]
        pip = landmarks[pts["pip"]]
        if tip.y < pip.y:
            conteo += 1

    tip = landmarks[PULGAR_TIP]
    ip = landmarks[PULGAR_IP]

    if handedness == "Right":
        levantado = tip.x < ip.x
    else:
        levantado = tip.x > ip.x

    if levantado:
        conteo += 1

    return conteo


def obtener_handedness(resultado):
    if not resultado.handedness:
        return "Right"

    categoria = resultado.handedness[0][0]
    return getattr(categoria, "category_name", None) or getattr(
        categoria, "display_name", None
    ) or "Right"


def decodificar_frame(imagen_bytes, es_bgr=True):
    np_arr = np.frombuffer(imagen_bytes, dtype=np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        try:
            frame = np.frombuffer(imagen_bytes, dtype=np.uint8).reshape((240, 320, 3))
        except Exception:
            return None

    if es_bgr:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    else:
        frame_rgb = frame

    return np.ascontiguousarray(frame_rgb)


def procesar_imagen(imagen_bytes, es_bgr=True):
    """
    Decodifica la imagen y aplica MediaPipe Tasks HandLandmarker.

    Retorna: (dedos, accion) o (0, "ninguna") si no detecta mano.
    """
    frame_rgb = decodificar_frame(imagen_bytes, es_bgr=es_bgr)
    if frame_rgb is None:
        return 0, "ninguna"

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    with landmarker_lock:
        resultado = landmarker.detect_for_video(mp_image, siguiente_timestamp_ms())

    if not resultado.hand_landmarks:
        return 0, "ninguna"

    landmarks = resultado.hand_landmarks[0]
    handedness = obtener_handedness(resultado)
    dedos = contar_dedos(landmarks, handedness)
    accion = MAPA_ACCIONES.get(dedos, "ninguna")

    return dedos, accion


@app.route("/ping", methods=["GET"])
def ping():
    """Endpoint de verificacion de estado."""
    return jsonify({
        "status": "ok",
        "version": "2.0",
        "modelo": "mediapipe-tasks-hand-landmarker",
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

    es_bgr = data.get("formato", "bgr") == "bgr"
    dedos, accion = procesar_imagen(imagen_bytes, es_bgr=es_bgr)

    return jsonify({
        "dedos": dedos,
        "accion": accion,
    })


def main():
    global landmarker

    parser = argparse.ArgumentParser(description="Servidor de deteccion de gestos")
    parser.add_argument("--host", default="0.0.0.0", help="Host a escuchar")
    parser.add_argument("--puerto", type=int, default=5000, help="Puerto")
    parser.add_argument("--debug", action="store_true", help="Modo debug Flask")
    parser.add_argument("--modelo", default=MODELO_DEFAULT, help="Ruta al modelo .task")
    args = parser.parse_args()

    landmarker = crear_landmarker(args.modelo)

    print("=" * 50)
    print("  Servidor Deteccion de Gestos")
    print("=" * 50)
    print("  Host:    %s" % args.host)
    print("  Puerto:  %d" % args.puerto)
    print("  Modelo:  MediaPipe Tasks HandLandmarker")
    print("  Archivo: %s" % args.modelo)
    print("=" * 50)
    print("\nEsperando frames del NAO...\n")

    app.run(host=args.host, port=args.puerto, debug=args.debug)


if __name__ == "__main__":
    main()
