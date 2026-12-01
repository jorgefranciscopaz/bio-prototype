"""Captura de muestras (sustituye a recolectar_estatico.py, recolectar_entrenar_automatico.py
y recolectar_dinamico.py). Escribe directamente en el esquema único, en la carpeta que
lee el entrenamiento (corrige A1/A2).

    python -m senas.interfaces.cli.recolectar estatico --usuario Ana
    python -m senas.interfaces.cli.recolectar estatico --usuario Ana --clases A B C --muestras 150
    python -m senas.interfaces.cli.recolectar dinamico --usuario Ana --clases HOLA GRACIAS --secuencias 30

Cambios de comportamiento respecto a los scripts antiguos (auditoría D1/D3/D4/D5):
- Antes de cada clase se espera ESPACIO y se descartan los primeros ``--descartar`` s
  (la mano se está colocando).
- Se toma como máximo ``--hz`` muestras por segundo (menos fotogramas casi idénticos).
- Una sola mano por frame en estático; las filas se escriben una vez por clase.
- Cada sesión es un archivo nuevo ``<usuario>_<AAAAMMDD_HHMMSS>.csv`` con timestamp real por fila.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

from senas.application.realtime import SequenceBuffer
from senas.config import CameraConfig, get_paths
from senas.domain.features import FRAME_DIM, SEQ_LEN
from senas.ml.datasets import (SEQUENCE_COLUMNS, STATIC_COLUMNS, append_rows, static_frame,
                               validate_identifier)

from . import overlay

log = logging.getLogger("recolectar")

LETRAS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "O", "P", "Q",
          "R", "S", "T", "U", "V", "W", "X", "Y"]
WINDOW = "Recoleccion"


class Abort(Exception):
    pass


def _key(delay=1) -> int:
    import cv2

    k = cv2.waitKey(delay) & 0xFF
    if k == ord("q"):
        raise Abort
    return k


def _wait_space(frames, tracker, mirror, msg):
    import cv2

    for frame in frames:
        shown, hands, _ = tracker.process(frame, mirror)
        overlay.draw_landmarks(shown, hands)
        overlay.text(shown, msg, 50, overlay.YELLOW)
        overlay.text(shown, "ESPACIO = empezar | Q = terminar", 90, overlay.WHITE, 0.7)
        cv2.imshow(WINDOW, shown)
        if _key() == 32:
            return


def capture_static(args, frames, tracker, out_path, user, session):
    import cv2

    for i, label in enumerate(args.clases):
        _wait_space(frames, tracker, args.espejo, f"[{i + 1}/{len(args.clases)}] Letra {label}")
        t0, last, rows, ts = time.time(), 0.0, [], []
        for frame in frames:
            now = time.time()
            shown, hands, _ = tracker.process(frame, args.espejo)
            warm = now - t0 < args.descartar
            if hands and not warm and now - last >= 1.0 / args.hz:
                rows.append(hands[0].points)
                ts.append(int(now * 1000))
                last = now
            overlay.draw_landmarks(shown, hands)
            overlay.text(shown, f"Letra {label}: {len(rows)}/{args.muestras}", 50, overlay.GREEN)
            if warm:
                overlay.text(shown, "Coloca la mano...", 90, overlay.YELLOW)
            overlay.progress_bar(shown, len(rows) / args.muestras)
            cv2.imshow(WINDOW, shown)
            _key()
            if len(rows) >= args.muestras:
                break
        if not rows:
            log.warning("%s: sin muestras (no se detectó la mano)", label)
            continue
        append_rows(out_path, static_frame([label] * len(rows), user, session, ts, np.stack(rows)), STATIC_COLUMNS)
        log.info("%s: %d muestras -> %s", label, len(rows), out_path.name)


def capture_dynamic(args, frames, tracker, out_path, user, session):
    import cv2

    for i, label in enumerate(args.clases):
        _wait_space(frames, tracker, args.espejo, f"[{i + 1}/{len(args.clases)}] Gesto {label}")
        buf = SequenceBuffer(SEQ_LEN, min_hands=1, require_pose=True, warmup_seconds=args.descartar)
        saved, ts = [], []
        last = 0.0
        for frame in frames:
            now = time.time()
            shown, hands, torso = tracker.process(frame, args.espejo)
            ok = buf.push(hands, torso, now)
            if buf.full and now - last >= args.intervalo:
                saved.append(buf.array().reshape(-1))
                ts.append(int(now * 1000))
                buf.clear()
                last = now
            overlay.draw_landmarks(shown, hands)
            overlay.text(shown, f"Gesto {label}: {len(saved)}/{args.secuencias}", 40, overlay.GREEN)
            overlay.text(shown, f"Buffer {len(buf)}/{SEQ_LEN} | pose {'ok' if torso is not None else 'no'}", 80,
                         overlay.GREEN if ok else overlay.RED, 0.8)
            cv2.imshow(WINDOW, shown)
            _key()
            if len(saved) >= args.secuencias:
                break
        if not saved:
            log.warning("%s: sin secuencias válidas", label)
            continue
        df = pd.DataFrame(np.stack(saved), columns=SEQUENCE_COLUMNS[4:])
        for col, val in (("timestamp_ms", ts), ("session_id", session), ("user_id", user), ("label", label)):
            df.insert(0, col, val)
        append_rows(out_path, df, SEQUENCE_COLUMNS)
        log.info("%s: %d secuencias (%d x %d) -> %s", label, len(saved), SEQ_LEN, FRAME_DIM, out_path.name)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tipo", choices=["estatico", "dinamico"])
    p.add_argument("--usuario", required=True)
    p.add_argument("--clases", nargs="+", help="Por defecto, las 24 letras (estático)")
    p.add_argument("--muestras", type=int, default=300, help="Muestras por letra (estático)")
    p.add_argument("--secuencias", type=int, default=30, help="Secuencias por gesto (dinámico)")
    p.add_argument("--intervalo", type=float, default=0.35, help="Segundos mínimos entre secuencias guardadas")
    p.add_argument("--hz", type=float, default=10.0, help="Máximo de muestras estáticas por segundo")
    p.add_argument("--descartar", type=float, default=1.0, help="Segundos iniciales descartados por clase")
    p.add_argument("--camara", type=int, default=0)
    p.add_argument("--dshow", action="store_true", help="Windows: usar CAP_DSHOW")
    p.add_argument("--espejo", action=argparse.BooleanOptionalAction, default=True,
                   help="Espejar la imagen (todas las capturas históricas lo hicieron)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    user = validate_identifier(args.usuario, "usuario")
    if args.clases is None:
        if args.tipo == "dinamico":
            p.error("--clases es obligatorio en modo dinámico")
        args.clases = LETRAS
    for c in args.clases:
        validate_identifier(c, "clase")
    session = f"{user}_{datetime.now():%Y%m%d_%H%M%S}"
    paths = get_paths()
    out = (paths.static_data if args.tipo == "estatico" else paths.dynamic_data) / f"{session}.csv"

    import cv2

    from senas.infrastructure.vision.camera import Camera
    from senas.infrastructure.vision.mediapipe_adapter import HandTracker

    dynamic = args.tipo == "dinamico"
    try:
        with Camera(CameraConfig(index=args.camara, use_dshow=args.dshow)) as cam, \
                HandTracker(max_num_hands=2 if dynamic else 1, with_pose=dynamic,
                            min_detection_confidence=0.7 if dynamic else 0.6,
                            min_tracking_confidence=0.7 if dynamic else 0.5) as tracker:
            frames = cam.frames()
            (capture_dynamic if dynamic else capture_static)(args, frames, tracker, out, user, session)
    except Abort:
        log.info("Captura interrumpida; las clases ya terminadas quedaron guardadas")
    finally:
        cv2.destroyAllWindows()
    log.info("Sesión %s -> %s", session, out if out.exists() else "(sin datos)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
