# -*- coding: utf-8 -*-
"""
cliente_http.py  —  Cliente HTTP para comunicarse con el servidor de deteccion (Python 2.7)
Envia frames codificados en base64 y recibe la accion detectada.
"""

import json
import urllib2
import socket


class ClienteDeteccion(object):

    def __init__(self, servidor_ip, puerto=5000, timeout=3):
        self.url     = "http://%s:%d/detectar" % (servidor_ip, puerto)
        self.timeout = timeout
        print("[Cliente] Servidor configurado en: %s" % self.url)

    def verificar_conexion(self):
        """
        Hace un ping al servidor antes de iniciar el loop.
        Retorna True si el servidor responde.
        """
        url_ping = self.url.replace("/detectar", "/ping")
        try:
            req  = urllib2.urlopen(url_ping, timeout=2)
            data = json.loads(req.read())
            print("[Cliente] Servidor OK — version: %s" % data.get("version", "?"))
            return True
        except Exception as e:
            print("[Cliente] ERROR: Servidor no responde en %s" % url_ping)
            print("[Cliente] Detalle: %s" % str(e))
            return False

    def enviar_frame(self, b64_imagen):
        """
        Envia un frame base64 al servidor y retorna el resultado.

        Parametros:
            b64_imagen: string base64 de la imagen

        Retorna: dict con {dedos, accion} o None si hay error
        """
        payload = json.dumps({
            "imagen": b64_imagen,
            "formato": "bgr"      # el servidor sabe que es BGR de NAO
        })

        try:
            req = urllib2.Request(
                self.url,
                payload,
                {"Content-Type": "application/json"}
            )
            respuesta = urllib2.urlopen(req, timeout=self.timeout)
            data      = json.loads(respuesta.read())
            return data

        except urllib2.URLError as e:
            print("[Cliente] ERROR de red: %s" % str(e))
            return None
        except socket.timeout:
            print("[Cliente] ERROR: Timeout al conectar con servidor.")
            return None
        except ValueError as e:
            print("[Cliente] ERROR al parsear respuesta JSON: %s" % str(e))
            return None
        except Exception as e:
            print("[Cliente] ERROR inesperado: %s" % str(e))
            return None
