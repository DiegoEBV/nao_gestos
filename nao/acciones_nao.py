# -*- coding: utf-8 -*-
"""
acciones_nao.py  —  Acciones del robot NAO (Python 2.7)
Cada accion corresponde a un numero de dedos detectado.
"""

import time
from naoqi import ALProxy


class AccionesNAO(object):

    def __init__(self, nao_ip, nao_port=9559):
        self.nao_ip   = nao_ip
        self.nao_port = nao_port
        self.motion   = None
        self.tts      = None
        self.postura  = None

    def conectar(self):
        """Inicializa todos los proxies necesarios."""
        try:
            self.motion  = ALProxy("ALMotion",        self.nao_ip, self.nao_port)
            self.tts     = ALProxy("ALTextToSpeech",  self.nao_ip, self.nao_port)
            self.postura = ALProxy("ALRobotPosture",  self.nao_ip, self.nao_port)
            # Configurar idioma
            self.tts.setLanguage("Spanish")
            # Activar rigidez para movimiento
            self.motion.setStiffnesses("Body", 1.0)
            print("[Acciones] Proxies conectados OK.")
            return True
        except Exception as e:
            print("[Acciones] ERROR al conectar: %s" % str(e))
            return False

    # ── Acciones por numero de dedos ────────────────────────────────────────

    def ejecutar(self, accion):
        """
        Dispatcher principal.
        Recibe el string de accion del servidor y llama al metodo correcto.
        """
        mapa = {
            "mover_brazos": self.mover_brazos,
            "caminar":       self.caminar,
            "decir_frase":   self.decir_frase,
        }
        metodo = mapa.get(accion)
        if metodo:
            print("[Acciones] Ejecutando: %s" % accion)
            try:
                metodo()
            except Exception as e:
                print("[Acciones] ERROR en %s: %s" % (accion, str(e)))
        else:
            print("[Acciones] Accion desconocida: %s" % accion)

    # ── 1 dedo: Mover brazos ────────────────────────────────────────────────

    def mover_brazos(self):
        """
        Levanta y baja ambos brazos suavemente.
        Usa angleInterpolationWithSpeed para movimiento suave.
        """
        articulaciones = [
            "LShoulderPitch",
            "RShoulderPitch",
            "LShoulderRoll",
            "RShoulderRoll",
        ]
        # Posicion arriba
        self.motion.angleInterpolationWithSpeed(
            ["LShoulderPitch", "RShoulderPitch"],
            [-0.8, -0.8],
            0.25  # fraccion de velocidad maxima
        )
        time.sleep(0.8)

        # Abrir brazos lateralmente
        self.motion.angleInterpolationWithSpeed(
            ["LShoulderRoll", "RShoulderRoll"],
            [0.8, -0.8],
            0.25
        )
        time.sleep(0.8)

        # Volver a posicion neutral
        self.motion.angleInterpolationWithSpeed(
            articulaciones,
            [1.4, 1.4, 0.2, -0.2],
            0.2
        )
        time.sleep(1.0)

    # ── 2 dedos: Caminar ────────────────────────────────────────────────────

    def caminar(self):
        """
        NAO da 3 pasos hacia adelante y se detiene.
        moveTo(x, y, theta): x=adelante(m), y=lateral(m), theta=giro(rad)
        """
        # Asegurar postura de pie antes de caminar
        self.postura.goToPosture("StandInit", 0.5)
        time.sleep(0.5)

        # Avanzar 40cm
        self.motion.moveTo(0.4, 0, 0)
        time.sleep(0.5)

    # ── 3 dedos: Decir frase ────────────────────────────────────────────────

    def decir_frase(self):
        """
        NAO saluda y dice una frase mientras hace un gesto.
        """
        # Mover cabeza al decir la frase (gesto natural)
        self.motion.angleInterpolationWithSpeed(
            ["HeadYaw", "HeadPitch"],
            [0.3, -0.2],
            0.15
        )
        self.tts.say("Hola! Te estoy viendo con mi camara. Reconoci tres dedos.")
        time.sleep(0.5)

        # Volver cabeza al centro
        self.motion.angleInterpolationWithSpeed(
            ["HeadYaw", "HeadPitch"],
            [0.0, 0.0],
            0.15
        )

    # ── Postura inicial ─────────────────────────────────────────────────────

    def postura_inicial(self):
        """Lleva al NAO a postura de pie estandar antes de comenzar."""
        try:
            self.postura.goToPosture("StandInit", 0.5)
            print("[Acciones] NAO en postura inicial.")
        except Exception as e:
            print("[Acciones] WARN postura inicial: %s" % str(e))

    def relajar(self):
        """Quita rigidez al finalizar para no forzar servos."""
        try:
            self.motion.setStiffnesses("Body", 0.0)
            print("[Acciones] Servos relajados.")
        except Exception as e:
            print("[Acciones] WARN al relajar: %s" % str(e))
