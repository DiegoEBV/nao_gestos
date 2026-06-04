"""
test_servidor.py  -  Prueba el servidor sin necesitar el robot NAO (Python 3)
Captura desde la webcam del PC y envia frames al servidor.

Uso:
    python test_servidor.py
    python test_servidor.py --servidor 192.168.1.5
"""

import base64
import json
import time
import argparse
import cv2
import urllib.request

SERVIDOR = "http://localhost:5000/detectar"

# Ajustes de rendimiento para que la prueba no sature CPU/HTTP.
ANCHO_CAMARA = 320
ALTO_CAMARA = 240
CALIDAD_JPG = 60
PROCESAR_CADA_N_FRAMES = 2
FPS_OBJETIVO = 10


def enviar_frame(b64, url):
    payload = json.dumps({"imagen": b64, "formato": "bgr"}).encode()
    req = urllib.request.Request(
        url, payload, {"Content-Type": "application/json"}
    )
    resp = urllib.request.urlopen(req, timeout=3)
    return json.loads(resp.read())


def enviar_accion(accion_url, dedos, accion):
    payload = json.dumps({"dedos": dedos, "accion": accion}).encode()
    req = urllib.request.Request(
        accion_url, payload, {"Content-Type": "application/json"}
    )
    resp = urllib.request.urlopen(req, timeout=0.5)
    return json.loads(resp.read())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--servidor", default="localhost")
    parser.add_argument("--puerto", type=int, default=5000)
    parser.add_argument(
        "--acciones",
        default=None,
        help="URL del puente de acciones para Choregraphe, ej: http://localhost:7000/accion",
    )
    args = parser.parse_args()

    url = "http://%s:%d/detectar" % (args.servidor, args.puerto)
    print("Conectando a: %s" % url)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: No se pudo abrir webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO_CAMARA)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO_CAMARA)

    print("Webcam OK. Mostrando ventana - presiona Q para salir.\n")

    frame_idx = 0
    dedos = 0
    accion = "ninguna"
    estado_acciones = "sin puente"
    intervalo = 1.0 / FPS_OBJETIVO

    while True:
        inicio = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # Enviar solo algunos frames al servidor para no saturar CPU/HTTP.
        if frame_idx % PROCESAR_CADA_N_FRAMES == 0:
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, CALIDAD_JPG])
            b64 = base64.b64encode(buf).decode()

            try:
                resp = enviar_frame(b64, url)
                dedos = resp["dedos"]
                accion = resp["accion"]
            except Exception:
                dedos, accion = 0, "error"

            if args.acciones and accion != "error":
                try:
                    puente_resp = enviar_accion(args.acciones, dedos, accion)
                    estado_acciones = "puente OK" if puente_resp.get("ok") else "puente error"
                except Exception:
                    estado_acciones = "puente error"

        cv2.putText(frame, "Dedos: %d" % dedos,
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.putText(frame, "Accion: %s" % accion,
                    (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
        cv2.putText(frame, "Choregraphe: %s" % estado_acciones,
                    (20, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
        cv2.imshow("Test NAO Gestos", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        transcurrido = time.time() - inicio
        espera = intervalo - transcurrido
        if espera > 0:
            time.sleep(espera)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
