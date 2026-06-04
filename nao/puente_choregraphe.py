# -*- coding: utf-8 -*-
"""
puente_choregraphe.py - Puente HTTP para mover NAO/Choregraphe desde la prueba local.

Este script debe ejecutarse con Python 2.7 y el SDK de NAOqi disponible.
Recibe acciones desde servidor/test_servidor.py y las ejecuta en el robot virtual
o real conectado por NAOqi.

Uso:
    python nao/puente_choregraphe.py --nao 127.0.0.1 --puerto-nao 9559 (COLOCAN SU PUERTO DEL ROBOT VIRUTAL)
"""

import argparse
import json

try:
    from BaseHTTPServer import BaseHTTPRequestHandler, HTTPServer
except ImportError:
    from http.server import BaseHTTPRequestHandler, HTTPServer

from acciones_nao import AccionesNAO
from antirebote import SistemaAntiRebote


acciones = None
antirebote = None


class HandlerAcciones(BaseHTTPRequestHandler):

    def _responder(self, codigo, data):
        body = json.dumps(data)
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/ping":
            self._responder(200, {"ok": True, "servicio": "puente_choregraphe"})
        else:
            self._responder(404, {"ok": False, "error": "Ruta no encontrada"})

    def do_POST(self):
        if self.path != "/accion":
            self._responder(404, {"ok": False, "error": "Ruta no encontrada"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            data = json.loads(raw)
            accion = data.get("accion", "ninguna")
        except Exception as e:
            self._responder(400, {"ok": False, "error": str(e)})
            return

        try:
            ejecutado = antirebote.procesar(accion)
            self._responder(200, {
                "ok": True,
                "accion": accion,
                "ejecutado": ejecutado,
            })
        except Exception as e:
            self._responder(500, {"ok": False, "error": str(e)})

    def log_message(self, formato, *args):
        return


def main():
    global acciones, antirebote

    parser = argparse.ArgumentParser(description="Puente de acciones para Choregraphe")
    parser.add_argument("--nao", default="127.0.0.1", help="IP del NAO o robot virtual")
    parser.add_argument("--puerto-nao", type=int, default=9559, help="Puerto NAOqi")
    parser.add_argument("--host", default="127.0.0.1", help="Host del puente HTTP")
    parser.add_argument("--puerto", type=int, default=7000, help="Puerto del puente HTTP")
    parser.add_argument("--frames", type=int, default=3, help="Frames para confirmar accion")
    parser.add_argument("--cooldown", type=float, default=4.0, help="Cooldown entre acciones")
    args = parser.parse_args()

    acciones = AccionesNAO(args.nao, args.puerto_nao)
    if not acciones.conectar():
        print("[Puente] FATAL: No se pudo conectar a NAOqi en %s:%d" % (
            args.nao, args.puerto_nao
        ))
        return

    acciones.postura_inicial()
    antirebote = SistemaAntiRebote(
        acciones,
        frames_requeridos=args.frames,
        cooldown=args.cooldown,
    )

    servidor = HTTPServer((args.host, args.puerto), HandlerAcciones)
    print("[Puente] Escuchando en http://%s:%d" % (args.host, args.puerto))
    print("[Puente] Conectado a NAOqi en %s:%d" % (args.nao, args.puerto_nao))
    print("[Puente] Esperando acciones desde test_servidor.py...")

    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\n[Puente] Cerrando...")
    finally:
        acciones.relajar()
        servidor.server_close()


if __name__ == "__main__":
    main()
