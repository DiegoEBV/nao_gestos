"""
servidor_deteccion.py  —  Servidor de deteccion de gestos (Python 3)
Recibe frames del NAO, cuenta dedos con MediaPipe y retorna la accion.

Requisitos:
    pip install flask mediapipe opencv-python numpy

Uso:
    python servidor_deteccion.py
    python servidor_deteccion.py --puerto 5000 --debug
"""

import base64
import argparse
import numpy as np
import cv2
import mediapipe as mp
from flask import Flask, request, jsonify

app = Flask(__name__)

# ── MediaPipe setup ─────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,        # False = modo video (mas eficiente)
    max_num_hands=1,                # Solo detectar una mano
    min_detection_confidence=0.70,
    min_tracking_confidence=0.60
)

# ── Mapa de dedos → accion ──────────────────────────────────────────────────
MAPA_ACCIONES = {
    0: "ninguna",
    1: "mover_brazos",
    2: "caminar",
    3: "decir_frase",
    4: "ninguna",
    5: "ninguna",
}

# ── Indices de landmarks MediaPipe ──────────────────────────────────────────
#
#  Cada dedo tiene 4 puntos: MCP(base) → PIP → DIP → TIP(punta)
#  Un dedo esta levantado si TIP.y < PIP.y (coordenadas: 0=arriba, 1=abajo)
#
#       4  TIP  ← punta
#       3  DIP
#       2  PIP  ← comparamos con TIP
#       1  MCP
#
DEDOS_LANDMARKS = {
    "indice":  {"tip": 8,  "pip": 6},
    "medio":   {"tip": 12, "pip": 10},
    "anular":  {"tip": 16, "pip": 14},
    "menique": {"tip": 20, "pip": 18},
}
# Pulgar: comparacion horizontal (eje X), no vertical
# TIP.x < IP.x significa levantado (mano derecha)
PULGAR_TIP = 4
PULGAR_IP  = 3


def contar_dedos(landmarks, handedness="Right"):
    """
    Cuenta los dedos levantados dados los landmarks de MediaPipe.

    Parametros:
        landmarks:   lista de NormalizedLandmark
        handedness:  "Right" o "Left" — afecta la logica del pulgar

    Retorna: int (0-5)
    """
    conteo = 0

    # ── Dedos 2-5 (indice al menique) ──────────────────────────────────────
    for nombre, pts in DEDOS_LANDMARKS.items():
        tip = landmarks[pts["tip"]]
        pip = landmarks[pts["pip"]]
        if tip.y < pip.y:   # TIP mas arriba que PIP = levantado
            conteo += 1

    # ── Pulgar: comparacion horizontal ─────────────────────────────────────
    tip = landmarks[PULGAR_TIP]
    ip  = landmarks[PULGAR_IP]

    if handedness == "Right":
        levantado = tip.x < ip.x   # mano derecha: pulgar va hacia la izquierda
    else:
        levantado = tip.x > ip.x   # mano izquierda: pulgar va hacia la derecha

    if levantado:
        conteo += 1

    return conteo


def procesar_imagen(imagen_bytes, es_bgr=True):
    """
    Decodifica la imagen y aplica MediaPipe.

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

    # Convertir a RGB para MediaPipe
    if es_bgr:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    else:
        frame_rgb = frame

    resultado = hands.process(frame_rgb)

    if not resultado.multi_hand_landmarks:
        return 0, "ninguna"

    # Tomar la primera mano detectada
    hand_landmarks = resultado.multi_hand_landmarks[0]

    # Determinar si es mano derecha o izquierda
    handedness = "Right"
    if resultado.multi_handedness:
        handedness = resultado.multi_handedness[0].classification[0].label

    dedos  = contar_dedos(hand_landmarks.landmark, handedness)
    accion = MAPA_ACCIONES.get(dedos, "ninguna")

    return dedos, accion


# ── Endpoints Flask ─────────────────────────────────────────────────────────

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
