# NAO Gestos — Control por reconocimiento de manos

Control del robot NAO mediante gestos con la mano usando la cámara del robot
y detección remota con MediaPipe en Python 3.

---

## Estructura del proyecto

```
nao_gestos/
│
├── nao/                        ← Se copia al robot NAO (Python 2.7)
│   ├── main_nao.py             ← Script principal — ejecutar aquí
│   ├── camara_nao.py           ← Captura de cámara del NAO
│   ├── acciones_nao.py         ← Movimientos del robot
│   ├── cliente_http.py         ← Comunicación con el servidor
│   └── antirebote.py           ← Lógica de debounce (3 capas)
│
└── servidor/                   ← Se ejecuta en tu PC (Python 3)
    ├── servidor_deteccion.py   ← Servidor Flask + MediaPipe
    ├── test_servidor.py        ← Prueba con webcam del PC (sin NAO)
    └── requirements.txt        ← Dependencias Python 3
```

---

## Gestos y acciones

| Dedos levantados | Acción           |
|-----------------|------------------|
| 1               | Mover brazos     |
| 2               | Caminar          |
| 3               | Decir frase      |
| 0, 4, 5         | Ninguna          |

---

## Instalación

### PC (servidor) — Python 3

```bash
cd servidor/
pip install -r requirements.txt
```

### NAO — Python 2.7

No requiere instalación. Solo copiar la carpeta `nao/` al robot:

```bash
scp -r nao/ nao@192.168.1.10:/home/nao/gestos/
```

---

## Ejecución

### Paso 1 — Iniciar el servidor en el PC

```bash
cd servidor/
python servidor_deteccion.py
# py -3.11 servidor_deteccion.py
```

Salida esperada:
```
==================================================
  Servidor Deteccion de Gestos
==================================================
  Host:    0.0.0.0
  Puerto:  5000
  Modelo:  MediaPipe Hands
==================================================
Esperando frames del NAO...
```

**Verificar que funciona (sin NAO):**
```bash
python test_servidor.py
```
Abre la webcam del PC y muestra la detección en pantalla.

---

### Paso 2 — Ejecutar en el NAO

Conectarse al NAO por SSH:
```bash
ssh nao@192.168.1.10
cd /home/nao/gestos/
python main_nao.py --nao 192.168.1.10 --servidor 192.168.1.5
```

Argumentos disponibles:
```
--nao       IP del robot NAO         (default: 192.168.1.10)
--servidor  IP del PC con el servidor (default: 192.168.1.5)
--puerto    Puerto del servidor       (default: 5000)
--fps       FPS de captura            (default: 10)
--frames    Frames para confirmar     (default: 5)
--cooldown  Cooldown en segundos      (default: 4.0)
```

---

## Red

Ambos dispositivos deben estar en la misma red WiFi.

```
[NAO] 192.168.1.10  ──WiFi──  [PC] 192.168.1.5:5000
```

Para encontrar la IP del NAO: presionar el botón del pecho.
Para encontrar la IP del PC: `hostname -I` (Linux/Mac) o `ipconfig` (Windows).

Verificar conectividad:
```bash
# Desde el NAO:
ping 192.168.1.5

# Desde el PC:
ping 192.168.1.10
curl http://localhost:5000/ping
```

---

## Flujo de datos

```
NAO captura frame (320x240 BGR)
         ↓
Codifica en base64
         ↓
POST HTTP → PC:5000/detectar
         ↓
MediaPipe cuenta dedos
         ↓
JSON {"dedos": 2, "accion": "caminar"}
         ↓
Anti-rebote (3 capas)
  1. ¿5 frames consecutivos iguales?
  2. ¿Pasaron 4 segundos desde última ejecución?
  3. ¿El robot no está ocupado?
         ↓
NAO ejecuta la acción
```

---

## Solución de problemas

**"client already registered" en la cámara**
El cliente anterior no se desuscribió. Se resuelve solo (camara_nao.py limpia clientes previos automáticamente).

**Servidor no responde**
- Verificar firewall: `sudo ufw allow 5000`
- Verificar que Flask escucha en `0.0.0.0`, no en `127.0.0.1`

**NAO no se mueve pero sí detecta**
- Verificar rigidez: `motion.setStiffnesses("Body", 1.0)`
- Verificar que el robot está en postura de pie

**Detección inestable**
- Reducir `--fps` a 5 para dar más tiempo al servidor
- Aumentar `--frames` a 8 para exigir más confirmaciones
- Mejorar la iluminación de la escena
