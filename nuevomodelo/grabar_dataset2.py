"""
grabar_dataset.py  —  Graba tu propio dataset de landmarks con la webcam (Python 3)

Graba los 21 landmarks de MediaPipe mientras muestras cada gesto frente
a la camara. Genera un landmarks.csv listo para usar con 2_entrenar_modelo.py

Uso:
    python grabar_dataset.py
    python grabar_dataset.py --muestras 300 --camara 0

Controles durante la grabacion:
    ESPACIO  → iniciar grabacion del gesto actual
    S        → saltar gesto actual
    Q        → salir y guardar lo que hay
"""

import cv2
import csv
import time
import argparse
import os
import mediapipe as mp
import numpy as np

# ── Configuracion de gestos ─────────────────────────────────────────────────
# Etiqueta : (nombre, instruccion visual)
GESTOS = {
    0: ("0 dedos",  "Cierra el puno completamente"),
    1: ("1 dedo",   "Levanta solo el dedo INDICE"),
    2: ("2 dedos",  "Levanta INDICE y MEDIO (paz)"),
    3: ("3 dedos",  "Levanta INDICE, MEDIO y ANULAR"),
    4: ("4 dedos",  "Levanta todos menos el PULGAR"),
    5: ("5 dedos",  "Abre la mano completamente"),
}

# Colores por estado
COLOR_ESPERA   = (0, 165, 255)   # naranja
COLOR_GRABANDO = (0, 255, 0)     # verde
COLOR_LISTO    = (255, 255, 255) # blanco
COLOR_ERROR    = (0, 0, 255)     # rojo

# ── MediaPipe ───────────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands      = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)


def normalizar_landmarks(landmarks):
    """
    Normaliza los landmarks igual que en el servidor:
    - Restar posicion de la muneca (punto 0)
    - Dividir por el valor maximo absoluto
    Retorna lista de 63 valores o None si falla.
    """
    coords = [(p.x, p.y, p.z) for p in landmarks]

    # Restar muneca
    mx, my, mz = coords[0]
    coords_norm = [(x - mx, y - my, z - mz) for x, y, z in coords]

    # Escalar
    todos  = [v for punto in coords_norm for v in punto]
    max_v  = max(abs(v) for v in todos)
    if max_v == 0:
        return None

    coords_scaled = [(x/max_v, y/max_v, z/max_v) for x, y, z in coords_norm]
    return [v for punto in coords_scaled for v in punto]


def dibujar_ui(frame, etiqueta, nombre, instruccion,
               estado, n_muestras, n_objetivo, n_total):
    """Dibuja toda la interfaz sobre el frame."""
    h, w = frame.shape[:2]

    # Fondo semitransparente superior
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 130), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Fondo semitransparente inferior
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h-80), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay2, 0.6, frame, 0.4, 0, frame)

    # Titulo: gesto actual
    cv2.putText(frame, "Gesto %d: %s" % (etiqueta, nombre),
                (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                COLOR_LISTO, 2)

    # Instruccion
    cv2.putText(frame, instruccion,
                (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                COLOR_ESPERA, 2)

    # Estado
    if estado == "esperando":
        texto_estado = "Presiona ESPACIO para iniciar"
        color_estado = COLOR_ESPERA
    elif estado == "grabando":
        texto_estado = "GRABANDO..."
        color_estado = COLOR_GRABANDO
    elif estado == "listo":
        texto_estado = "Gesto completado!"
        color_estado = COLOR_LISTO
    else:
        texto_estado = estado
        color_estado = COLOR_ERROR

    cv2.putText(frame, texto_estado,
                (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                color_estado, 2)

    # Barra de progreso del gesto actual
    if n_objetivo > 0:
        progreso = min(n_muestras / n_objetivo, 1.0)
        ancho_barra = int((w - 30) * progreso)
        cv2.rectangle(frame, (15, 110), (w-15, 125), (50, 50, 50), -1)
        cv2.rectangle(frame, (15, 110), (15 + ancho_barra, 125),
                      COLOR_GRABANDO, -1)
        cv2.putText(frame, "%d / %d" % (n_muestras, n_objetivo),
                    (w//2 - 30, 123),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_LISTO, 1)

    # Info inferior
    cv2.putText(frame,
                "Total acumulado: %d muestras  |  S=saltar  Q=guardar y salir" % n_total,
                (15, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                COLOR_LISTO, 1)


def grabar_gesto(cap, etiqueta, nombre, instruccion,
                 n_objetivo, pausa_preparacion=5):
    """
    Graba muestras para un gesto especifico.

    Flujo:
      1. Muestra instruccion, espera que el usuario presione ESPACIO
      2. Cuenta regresiva de preparacion
      3. Graba hasta alcanzar n_objetivo muestras
      4. Retorna lista de filas [etiqueta, f0..f62]
    """
    filas     = []
    estado    = "esperando"
    cuenta    = pausa_preparacion
    t_cuenta  = time.time()

    print("\n--- Gesto %d: %s ---" % (etiqueta, nombre))
    print("   %s" % instruccion)
    print("   Presiona ESPACIO en la ventana para iniciar")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)   # espejo horizontal (mas natural)
        h, w  = frame.shape[:2]

        # Procesar con MediaPipe
        rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultado = hands.process(rgb)

        # Dibujar landmarks si hay mano
        mano_detectada = False
        if resultado.multi_hand_landmarks:
            mano_detectada = True
            mp_drawing.draw_landmarks(
                frame,
                resultado.multi_hand_landmarks[0],
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255,255,255), thickness=1)
            )

        # Indicador de mano detectada
        color_ind = (0, 255, 0) if mano_detectada else (0, 0, 255)
        cv2.circle(frame, (w-30, 30), 12, color_ind, -1)
        cv2.putText(frame, "Mano" if mano_detectada else "Sin mano",
                    (w-90, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    color_ind, 1)

        # Logica de estados
        if estado == "contando":
            restante = pausa_preparacion - int(time.time() - t_cuenta)
            if restante <= 0:
                estado = "grabando"
                print("   Grabando...")
            else:
                estado_texto = "Preparate... %d" % restante
                dibujar_ui(frame, etiqueta, nombre, instruccion,
                           estado_texto, len(filas), n_objetivo,
                           len(filas))

        if estado == "grabando":
            if mano_detectada:
                features = normalizar_landmarks(
                    resultado.multi_hand_landmarks[0].landmark
                )
                if features:
                    filas.append([etiqueta] + features)

            if len(filas) >= n_objetivo:
                estado = "listo"
                print("   Completado: %d muestras" % len(filas))

        if estado != "contando":
            dibujar_ui(frame, etiqueta, nombre, instruccion,
                       estado, len(filas), n_objetivo, len(filas))

        cv2.imshow("Grabador de Dataset NAO", frame)

        tecla = cv2.waitKey(1) & 0xFF

        if tecla == ord(' '):
            if estado == "esperando":
                estado   = "contando"
                t_cuenta = time.time()
            elif estado == "listo":
                break   # avanzar al siguiente gesto

        elif tecla == ord('s') or tecla == ord('S'):
            print("   Gesto saltado.")
            return [], False   # filas vacias, no salir

        elif tecla == ord('q') or tecla == ord('Q'):
            return filas, True   # True = señal de salir

        elif estado == "listo":
            pass

    return filas, False


def guardar_csv(filas_nuevas, archivo_salida):
    """
    Agrega filas nuevas al CSV existente (modo append).
    Si el archivo no existe, lo crea con cabecera.
    Nunca sobreescribe datos anteriores.
    """
    cabecera = ["etiqueta"]
    for i in range(21):
        cabecera += ["x%d" % i, "y%d" % i, "z%d" % i]

    archivo_existe = os.path.exists(archivo_salida)

    with open(archivo_salida, "a", newline="") as f:   # "a" = append
        writer = csv.writer(f)
        if not archivo_existe:
            writer.writerow(cabecera)   # cabecera solo si es nuevo
        writer.writerows(filas_nuevas)

    print("CSV actualizado: %s (+%d muestras)" % (archivo_salida, len(filas_nuevas)))


def mostrar_resumen(todas_filas):
    """Muestra distribucion final por clase."""
    import collections
    conteo = collections.Counter(f[0] for f in todas_filas)

    print("\n" + "=" * 40)
    print("  RESUMEN FINAL")
    print("=" * 40)
    for etiqueta in sorted(GESTOS.keys()):
        nombre = GESTOS[etiqueta][0]
        n      = conteo.get(etiqueta, 0)
        barra  = "█" * (n // 10)
        ok     = "✓" if n > 50 else "⚠ pocas muestras"
        print("  %s: %4d muestras %s %s" % (nombre, n, barra, ok))
    print("  Total: %d muestras" % len(todas_filas))
    print("=" * 40)


# ── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Graba dataset de landmarks para el NAO"
    )
    parser.add_argument("--muestras",  type=int, default=300,
                        help="Muestras por gesto (default: 300)")
    parser.add_argument("--camara",    type=int, default=0,
                        help="Indice de camara (default: 0)")
    parser.add_argument("--salida",    default="landmarks.csv",
                        help="Archivo CSV de salida (default: landmarks.csv)")
    parser.add_argument("--preparacion", type=int, default=3,
                        help="Segundos de preparacion (default: 3)")
    parser.add_argument("--gestos",    default="0,1,2,3,4,5",
                        help="Gestos a grabar (default: 0,1,2,3,4,5)")
    args = parser.parse_args()

    # Parsear gestos a grabar
    gestos_a_grabar = [int(g) for g in args.gestos.split(",")]

    print("=" * 50)
    print("  Grabador de Dataset — NAO Gestos")
    print("=" * 50)
    print("  Muestras por gesto: %d" % args.muestras)
    print("  Camara:             %d" % args.camara)
    print("  Gestos a grabar:    %s" % gestos_a_grabar)
    print("  Salida:             %s" % args.salida)
    print("=" * 50)

    # Abrir camara
    cap = cv2.VideoCapture(args.camara)
    if not cap.isOpened():
        print("ERROR: No se pudo abrir la camara %d" % args.camara)
        exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Mostrar estado actual del CSV si existe
    n_previas = 0
    if os.path.exists(args.salida):
        import pandas as pd
        try:
            df_prev = pd.read_csv(args.salida)
            n_previas = len(df_prev)
            conteo_prev = df_prev["etiqueta"].value_counts().sort_index()
            print("\nCSV existente — %d muestras previas:" % n_previas)
            for cls, n in conteo_prev.items():
                nombre_cls = GESTOS.get(int(cls), ("?",""))[0]
                print("  Gesto %d (%s): %d muestras" % (int(cls), nombre_cls, n))
        except Exception:
            print("CSV existente encontrado.")

    salir        = False
    total_nuevas = 0

    for etiqueta in gestos_a_grabar:
        if salir:
            break
        if etiqueta not in GESTOS:
            continue

        nombre, instruccion = GESTOS[etiqueta]
        filas, salir = grabar_gesto(
            cap, etiqueta, nombre, instruccion,
            args.muestras, args.preparacion
        )

        if filas:
            # Guardar solo las filas nuevas en modo append
            guardar_csv(filas, args.salida)
            total_nuevas += len(filas)
            print("   Nuevas este gesto: %d | Total nuevas sesion: %d" % (
                len(filas), total_nuevas))

    cap.release()
    cv2.destroyAllWindows()

    # Resumen final leyendo el CSV completo
    if os.path.exists(args.salida):
        import pandas as pd
        df_final = pd.read_csv(args.salida)
        print("\n" + "=" * 40)
        print("  RESUMEN FINAL DEL CSV")
        print("=" * 40)
        conteo = df_final["etiqueta"].value_counts().sort_index()
        for cls, n in conteo.items():
            nombre_cls = GESTOS.get(int(cls), ("?",""))[0]
            barra = "█" * (n // 30)
            ok    = "✓" if n >= 200 else "⚠ pocas"
            print("  Gesto %d (%s): %4d  %s %s" % (int(cls), nombre_cls, n, barra, ok))
        print("  Total: %d muestras" % len(df_final))
        print("=" * 40)
        print("\nSiguiente paso:")
        print("  py -3.11 2_entrenar_modelo.py --csv %s" % args.salida)
    else:
        print("No se grabaron muestras.")


if __name__ == "__main__":
    main()
