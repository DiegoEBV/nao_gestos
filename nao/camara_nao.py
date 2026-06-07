# -*- coding: utf-8 -*-
"""
camara_nao.py  —  Modulo de captura de camara para NAO (Python 2.7)
Maneja la suscripcion, captura y codificacion de frames.
"""

import base64
import time
from naoqi import ALProxy

# ── Parametros de camara NAO ────────────────────────────────────────────────
# Resolucion: 0=QQVGA(160x120), 1=QVGA(320x240), 2=VGA(640x480)
# ColorSpace: 13=BGR, 11=RGB, 9=YUV422
# FPS: 5, 10, 15, 30

RESOLUCION  = 1   # QVGA 320x240 — buen balance velocidad/calidad
COLOR_SPACE = 13  # BGR — compatible con OpenCV en el servidor
FPS         = 10  # 10 frames por segundo

NOMBRE_CLIENTE = "nao_gestos_cam"


class CamaraNAO(object):

    def __init__(self, nao_ip, nao_port=9559):
        self.nao_ip    = nao_ip
        self.nao_port  = nao_port
        self.proxy     = None
        self.cliente   = None
        self._conectado = False

    # ── Conexion ────────────────────────────────────────────────────────────

    def conectar(self):
        """Conecta al proxy de video del NAO."""
        try:
            self.proxy = ALProxy("ALVideoDevice", self.nao_ip, self.nao_port)
            print("[Camara] Proxy ALVideoDevice conectado en %s:%d"
                  % (self.nao_ip, self.nao_port))
            return True
        except Exception as e:
            print("[Camara] ERROR al conectar proxy: %s" % str(e))
            return False

    def suscribir(self):
        """
        Suscribe un cliente a la camara.
        Siempre desuscribir clientes viejos antes de suscribir uno nuevo
        para evitar el error 'client already registered'.
        """
        if self.proxy is None:
            print("[Camara] ERROR: Debes llamar conectar() primero.")
            return False

        # Limpiar cliente previo si existe
        self._limpiar_cliente()

        try:
            #self.cliente = self.proxy.subscribe(
            #    NOMBRE_CLIENTE,
            #    RESOLUCION,
            #    COLOR_SPACE,
            #    FPS
            #)
            self.cliente = self.proxy.subscribeCamera(
                NOMBRE_CLIENTE,
                0,
                RESOLUCION,
                COLOR_SPACE,
                FPS
            ) # prueba

            self._conectado = True

            #print("Camara simulada:", self.proxy.isCameraSimulated()) # prueba

            print("[Camara] Suscrito OK - res=%d colorspace=%d fps=%d"
                  % (RESOLUCION, COLOR_SPACE, FPS))
            return True
        except Exception as e:
            print("[Camara] ERROR al suscribir: %s" % str(e))
            return False

    def _limpiar_cliente(self):
        """Desuscribe cliente anterior si existe (evita errores al reiniciar)."""
        try:
            self.proxy.unsubscribe(NOMBRE_CLIENTE)
            print("[Camara] Cliente previo desuscrito.")
        except Exception:
            pass  # No habia cliente previo, OK

    # ── Captura ─────────────────────────────────────────────────────────────

    def capturar_frame(self):
        """
        Captura un frame y retorna los bytes de la imagen.

        Estructura del array retornado por ALVideoDevice:
          [0] width
          [1] height
          [2] layers (canales de color)
          [3] colorspace
          [4] timestamp (segundos)
          [5] timestamp (microsegundos)
          [6] IMAGE DATA (bytes)
          [7] camera id
          [8] left angle
          [9] top angle
          [10] right angle
          [11] bottom angle

        Retorna: bytes de imagen o None si falla
        """
        if not self._conectado:
            print("[Camara] ERROR: No hay suscripcion activa.")
            return None

        try:
            imagen = self.proxy.getImageRemote(self.cliente)
            if imagen is None:
                print("[Camara] WARN: Frame nulo recibido.")
                return None

            ancho  = imagen[0]
            alto   = imagen[1]
            datos  = imagen[6]

            # Convertir a bytes (compatible Python 2.7)
            bytes_imagen = bytes(bytearray(datos))

            return bytes_imagen, ancho, alto

        except Exception as e:
            print("[Camara] ERROR al capturar frame: %s" % str(e))
            return None

    def capturar_b64(self):
        """
        Captura un frame y lo retorna como string base64.
        Listo para enviar por HTTP.

        Retorna: (b64_string, ancho, alto) o None si falla
        """
        resultado = self.capturar_frame()
        if resultado is None:
            return None

        bytes_img, ancho, alto = resultado
        b64 = base64.b64encode(bytes_img)
        return b64, ancho, alto

    # ── Cierre ──────────────────────────────────────────────────────────────

    def desconectar(self):
        """Desuscribe la camara correctamente. SIEMPRE llamar al terminar."""
        if self.proxy and self._conectado:
            try:
                self.proxy.unsubscribe(self.cliente)
                self._conectado = False
                print("[Camara] Desuscrito correctamente.")
            except Exception as e:
                print("[Camara] WARN al desuscribir: %s" % str(e))

    # ── Context manager ─────────────────────────────────────────────────────
    # Permite usar: with CamaraNAO(ip) as cam:

    def __enter__(self):
        self.conectar()
        self.suscribir()
        return self

    def __exit__(self, *args):
        self.desconectar()


# ── Test standalone ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    ip = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"

    print("Probando camara en %s..." % ip)
    with CamaraNAO(ip) as cam:
        for i in range(5):
            resultado = cam.capturar_b64()
            if resultado:
                b64, w, h = resultado
                print("Frame %d: %dx%d — %d bytes b64" % (i+1, w, h, len(b64)))
            time.sleep(0.3)
    print("Test finalizado.")
