# -*- coding: utf-8 -*-
"""
main_nao.py  —  Script principal del robot NAO (Python 2.7)
Orquesta camara, cliente HTTP y anti-rebote en el loop principal.

Uso:
    python main_nao.py --nao 192.168.1.10 --servidor 192.168.1.5
"""

import sys
import time
import argparse

from camara_nao    import CamaraNAO
from acciones_nao  import AccionesNAO
from cliente_http  import ClienteDeteccion
from antirebote    import SistemaAntiRebote


# ── Configuracion por defecto ───────────────────────────────────────────────
#NAO_IP       = "127.0.0.1"
NAO_IP       = "169.254.153.88"
NAO_PORT     = 9559
SERVIDOR_IP  = "10.183.145.92"
SERVIDOR_PORT = 5000
INTERVALO    = 0.1   # segundos entre capturas (~10 fps)

FRAMES_CONFIRMAR = 5    # frames consecutivos para confirmar gesto
COOLDOWN_SEG     = 4.0  # segundos entre ejecuciones


def parsear_args():
    parser = argparse.ArgumentParser(
        description="Control de NAO por gestos con deteccion remota"
    )
    parser.add_argument("--nao",       default=NAO_IP,
                        help="IP del robot NAO (default: %s)" % NAO_IP)
    parser.add_argument("--servidor",  default=SERVIDOR_IP,
                        help="IP del servidor de deteccion (default: %s)" % SERVIDOR_IP)
    parser.add_argument("--puerto",    type=int, default=SERVIDOR_PORT,
                        help="Puerto del servidor (default: %d)" % SERVIDOR_PORT)
    parser.add_argument("--fps",       type=float, default=1.0/INTERVALO,
                        help="FPS de captura (default: 10)")
    parser.add_argument("--frames",    type=int, default=FRAMES_CONFIRMAR,
                        help="Frames para confirmar gesto (default: %d)" % FRAMES_CONFIRMAR)
    parser.add_argument("--cooldown",  type=float, default=COOLDOWN_SEG,
                        help="Cooldown en segundos (default: %.1f)" % COOLDOWN_SEG)
    return parser.parse_args()


def main():
    args      = parsear_args()
    intervalo = 1.0 / args.fps

    print("=" * 50)
    print("  NAO Gestos — Control por camara")
    print("=" * 50)
    print("  NAO:       %s:%d" % (args.nao, NAO_PORT))
    print("  Servidor:  %s:%d" % (args.servidor, args.puerto))
    print("  FPS:       %.1f" % args.fps)
    print("  Frames:    %d para confirmar" % args.frames)
    print("  Cooldown:  %.1fs" % args.cooldown)
    print("=" * 50)

    # ── 1. Inicializar modulos ───────────────────────────────────────────────

    cliente   = ClienteDeteccion(args.servidor, args.puerto)
    acciones  = AccionesNAO(args.nao, NAO_PORT)
    antirebote = None
    camara    = CamaraNAO(args.nao, NAO_PORT)

    # ── 2. Verificar servidor ────────────────────────────────────────────────
    print("\n[Main] Verificando servidor de deteccion...")
    if not cliente.verificar_conexion():
        print("[Main] FATAL: No se puede continuar sin servidor.")
        print("[Main] Asegurate de que servidor_deteccion.py este corriendo en %s" % args.servidor)
        sys.exit(1)

    # ── 3. Conectar NAO ──────────────────────────────────────────────────────
    print("\n[Main] Conectando con NAO...")
    if not acciones.conectar():
        print("[Main] FATAL: No se pudo conectar con NAO en %s" % args.nao)
        sys.exit(1)

    # Postura inicial
    acciones.postura_inicial()

    # ── 4. Inicializar anti-rebote ───────────────────────────────────────────
    antirebote = SistemaAntiRebote(
        acciones,
        frames_requeridos=args.frames,
        cooldown=args.cooldown
    )

    # ── 5. Conectar camara ───────────────────────────────────────────────────
    print("\n[Main] Conectando camara NAO...")
    if not camara.conectar():
        print("[Main] FATAL: No se pudo conectar camara.")
        acciones.relajar()
        sys.exit(1)

    if not camara.suscribir():
        print("[Main] FATAL: No se pudo suscribir a la camara.")
        acciones.relajar()
        sys.exit(1)

    # ── 6. Loop principal ────────────────────────────────────────────────────
    print("\n[Main] Iniciando deteccion. Ctrl+C para salir.\n")
    errores_consecutivos = 0
    MAX_ERRORES = 10

    try:
        while True:
            t_inicio = time.time()

            # Capturar frame
            resultado_cam = camara.capturar_b64()
            if resultado_cam is None:
                errores_consecutivos += 1
                print("[Main] WARN: Frame perdido (%d/%d)" % (errores_consecutivos, MAX_ERRORES))
                if errores_consecutivos >= MAX_ERRORES:
                    print("[Main] ERROR: Demasiados frames perdidos. Reconectando camara...")
                    camara.desconectar()
                    time.sleep(1)
                    camara.suscribir()
                    errores_consecutivos = 0
                continue

            errores_consecutivos = 0
            b64_img, ancho, alto = resultado_cam

            # Enviar al servidor
            respuesta = cliente.enviar_frame(b64_img)
            if respuesta is None:
                print("[Main] WARN: Sin respuesta del servidor.")
                continue

            dedos  = respuesta.get("dedos", 0)
            accion = respuesta.get("accion", "ninguna")

            # Mostrar estado en consola
            barra = "#" * dedos + "-" * (5 - dedos)
            print("[Main] Dedos: [%s] %d | Accion: %-15s | %s" % (
                barra, dedos, accion,
                "OCUPADO" if antirebote.bloqueador.esta_ocupado else "listo"
            ))

            # Procesar con anti-rebote
            antirebote.procesar(accion)

            # Mantener intervalo de tiempo
            t_transcurrido = time.time() - t_inicio
            espera = intervalo - t_transcurrido
            if espera > 0:
                time.sleep(espera)

    except KeyboardInterrupt:
        print("\n[Main] Interrupcion por usuario.")

    finally:
        print("[Main] Cerrando sistema...")
        camara.desconectar()
        acciones.relajar()
        print("[Main] Sistema cerrado correctamente.")


if __name__ == "__main__":
    # video = ALProxy("ALVideoDevice", "127.0.0.1", 59606)
    #   for m in video.getMethodList():
    #   print(m)
    main()
