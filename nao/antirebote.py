# -*- coding: utf-8 -*-
"""
antirebote.py  —  Logica de debounce para gestos (Python 2.7)
Tres capas: confirmacion por frames, cooldown por tiempo, bloqueo por ejecucion.
"""

import time
import threading


class ConfirmadorGesto(object):
    """
    Capa 1: Solo confirma un gesto cuando aparece N frames consecutivos.
    Evita falsos positivos por gestos accidentales o frames ruidosos.
    """

    def __init__(self, frames_requeridos=5):
        self.frames_requeridos = frames_requeridos
        self.gesto_actual      = None
        self.contador          = 0

    def confirmar(self, gesto_nuevo):
        """
        Retorna el gesto confirmado o None si aun no alcanza el umbral.
        Solo retorna el gesto en el frame EXACTO en que se confirma
        (contador == N), no en los siguientes, para evitar re-ejecucion.
        """
        if gesto_nuevo == self.gesto_actual:
            self.contador += 1
        else:
            self.gesto_actual = gesto_nuevo
            self.contador     = 1

        if self.contador == self.frames_requeridos:
            return self.gesto_actual

        return None

    def resetear(self):
        self.gesto_actual = None
        self.contador     = 0


class AntiReboteTiempo(object):
    """
    Capa 2: Cooldown temporal entre ejecuciones de la misma accion.
    Permite cambiar de accion sin esperar el cooldown.
    """

    def __init__(self, cooldown=4.0):
        self.cooldown       = cooldown  # segundos
        self.ultima_accion  = None
        self.ultimo_tiempo  = 0.0

    def debe_ejecutar(self, accion):
        """
        True si la accion puede ejecutarse ahora.
        - Accion diferente: siempre ejecuta
        - Misma accion: espera cooldown segundos
        """
        if accion == "ninguna":
            return False

        ahora         = time.time()
        tiempo_pasado = ahora - self.ultimo_tiempo
        es_nueva      = (accion != self.ultima_accion)
        cooldown_ok   = (tiempo_pasado >= self.cooldown)

        if es_nueva or cooldown_ok:
            self.ultima_accion = accion
            self.ultimo_tiempo = ahora
            return True

        # Mostrar tiempo restante para debug
        restante = self.cooldown - tiempo_pasado
        print("[AntiRebote] Cooldown activo — %.1fs restantes" % restante)
        return False


class BloqueadorEjecucion(object):
    """
    Capa 3: Impide enviar nuevas ordenes al NAO mientras ejecuta una accion.
    Usa un hilo separado para no bloquear el loop de captura.
    """

    def __init__(self, acciones_nao):
        self.acciones = acciones_nao
        self.ocupado  = False
        self.lock     = threading.Lock()

    def ejecutar(self, accion):
        """
        Lanza la accion en un hilo separado si el robot no esta ocupado.
        Retorna True si se lanzo, False si estaba ocupado.
        """
        with self.lock:
            if self.ocupado:
                print("[Bloqueador] NAO ocupado, ignorando: %s" % accion)
                return False
            self.ocupado = True

        hilo = threading.Thread(
            target=self._ejecutar_en_hilo,
            args=(accion,)
        )
        hilo.daemon = True  # No bloquea el cierre del programa
        hilo.start()
        return True

    def _ejecutar_en_hilo(self, accion):
        try:
            self.acciones.ejecutar(accion)
        except Exception as e:
            print("[Bloqueador] ERROR en hilo: %s" % str(e))
        finally:
            with self.lock:
                self.ocupado = False
            print("[Bloqueador] Accion completada, robot libre.")

    @property
    def esta_ocupado(self):
        with self.lock:
            return self.ocupado


class SistemaAntiRebote(object):
    """
    Orquestador que combina las 3 capas en una sola interfaz.
    Uso:
        sistema = SistemaAntiRebote(acciones_nao, frames=5, cooldown=4.0)
        sistema.procesar("caminar")  # llama internamente a las 3 capas
    """

    def __init__(self, acciones_nao, frames_requeridos=5, cooldown=4.0):
        self.confirmador = ConfirmadorGesto(frames_requeridos)
        self.tiempo      = AntiReboteTiempo(cooldown)
        self.bloqueador  = BloqueadorEjecucion(acciones_nao)

    def procesar(self, accion_raw):
        """
        Procesa la accion cruda que viene del servidor.
        Pasa por las 3 capas en orden.
        Retorna True si se ejecuto, False si fue filtrada.
        """
        # Capa 1: confirmar por frames
        accion_confirmada = self.confirmador.confirmar(accion_raw)
        if accion_confirmada is None:
            return False

        # Capa 2: cooldown de tiempo
        if not self.tiempo.debe_ejecutar(accion_confirmada):
            return False

        # Capa 3: verificar que NAO no este ocupado y lanzar
        lanzado = self.bloqueador.ejecutar(accion_confirmada)
        if lanzado:
            print("[AntiRebote] >>> Accion lanzada: %s" % accion_confirmada)
        return lanzado
