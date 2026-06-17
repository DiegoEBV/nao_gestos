"""
test_servidor2.py  —  Prueba el servidor sin necesitar el robot NAO (Python 3.11)
Captura desde la webcam del PC y envia frames al servidor.

Uso:
    python test_servidor2.py
    python test_servidor2.py --servidor 192.168.1.5
"""

import base64
import json
import time
import argparse
import cv2
import urllib.request

SERVIDOR = "http://localhost:5000/detectar"


def enviar_frame(b64, url):
    payload = json.dumps({"imagen": b64, "formato": "bgr"}).encode()
    req = urllib.request.Request(
        url, payload, {"Content-Type": "application/json"}
    )
    resp = urllib.request.urlopen(req, timeout=3)
    return json.loads(resp.read())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--servidor", default="localhost")
    parser.add_argument("--puerto", type=int, default=5000)
    args = parser.parse_args()

    url = "http://%s:%d/detectar" % (args.servidor, args.puerto)
    print("Conectando a: %s" % url)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: No se pudo abrir webcam.")
        return

    print("Webcam OK. Mostrando ventana — presiona Q para salir.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Codificar frame
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        b64 = base64.b64encode(buf).decode()

        # Enviar al servidor
        try:
            resp = enviar_frame(b64, url)
            dedos  = resp["dedos"]
            accion = resp["accion"]
        except Exception as e:
            dedos, accion = 0, "error"

        # Mostrar en ventana
        cv2.putText(frame, "Dedos: %d" % dedos,
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.putText(frame, "Accion: %s" % accion,
                    (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
        cv2.imshow("Test NAO Gestos", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
