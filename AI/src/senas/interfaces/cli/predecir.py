"""Predicción en tiempo real con cámara (sustituye a predecir_en_tiempo_real.py,
predecir_personalizado.py y predecir_secuencias.py).

    python -m senas.interfaces.cli.predecir estatico                 # elige el modelo en un menú
    python -m senas.interfaces.cli.predecir estatico --modelo letras_v1 --firebase
    python -m senas.interfaces.cli.predecir dinamico --modelo gestos_v1 --voz

Estático: escritura de frases con confirmación por consenso, botones virtuales
(ENVIAR / BACKSPACE / ESPACIO) y teclado [ESPACIO] [BACKSPACE] [ENTER] [Q]. La frase
se envía a Firebase solo al pulsar ENVIAR/ENTER, como antes.
Dinámico: buffer de 45 frames (manos + pose), anuncio por pantalla y, opcionalmente, voz.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

from senas.application.realtime import (DwellButtons, LetterConfirmer, Phrase, SequenceBuffer,
                                        SequenceRecognizer, StaticRecognizer)
from senas.config import CameraConfig, get_paths
from senas.domain.errors import SenasError
from senas.ml import registry

from . import overlay

log = logging.getLogger("predecir")
TASKS = {"estatico": "static", "dinamico": "sequence"}


def choose_model(task: str, name: str | None):
    root = get_paths().models
    if name is None:
        available = [m for m in registry.list_models(root, task) if "error" not in m]
        if not available:
            raise SenasError(f"No hay modelos '{task}' en {root}. Entrena uno con senas.interfaces.cli.entrenar")
        for i, m in enumerate(available, 1):
            louo = (m["metrics"].get("louo") or [{}])[0].get("mean_accuracy")
            print(f"{i}. {m['name']}  ({len(m['classes'])} clases, {m['feature_version']}"
                  f"{f', LOUO {louo:.3f}' if louo else ''})")
        while True:
            choice = input("Número del modelo: ").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(available):
                name = available[int(choice) - 1]["name"]
                break
            print("Opción inválida")
    clf, meta = registry.load_model(root / registry.validate_model_name(name), expected_task=task)
    log.info("Modelo %s: %d clases, features %s", name, len(clf.classes), meta["feature_version"])
    return clf, meta


def run_static(args, cam, tracker, publisher):
    import cv2

    clf, meta = choose_model("static", args.modelo)
    recognizer = StaticRecognizer(clf, meta["feature_version"])
    confirmer = LetterConfirmer(threshold=args.umbral, window=args.ventana, min_votes=args.votos,
                                min_change_seconds=args.cambio_min, repeat_seconds=args.repetir)
    buttons = DwellButtons(require_two_hands=args.botones == "dos-manos")
    phrase = Phrase()
    shown_pred, frame_no = None, 0

    def send():
        final = phrase.take()
        confirmer.reset(time.time())
        if not final:
            return
        if publisher is not None:
            publisher.publish(final)
            log.info("Frase encolada para Firebase: %s", final)
        else:
            log.info("Frase final (Firebase desactivado): %s", final)

    actions = {"ESPACIO": phrase.space, "BACKSPACE": phrase.backspace, "ENVIAR": send}

    for frame in cam.frames():
        frame_no += 1
        now = time.time()
        shown, hands, _ = tracker.process(frame, args.espejo)
        h, w = shown.shape[:2]

        target, pointing = buttons.hit(hands, w, h)
        action, progress = buttons.update(target, now)
        if pointing is not None:
            overlay.fingertip(shown, *hands[pointing].index_tip_px(w, h))
        overlay.buttons(shown, buttons.layout(w, h), buttons.hover, progress)

        if not hands:
            shown_pred = None
            confirmer.update(None, now)
        elif frame_no % args.cada == 0:
            # La mano que está señalando un botón no se clasifica como letra.
            shown_pred = recognizer.predict(hands, exclude={pointing} if pointing is not None else set())
            letter = confirmer.update(shown_pred, now)
            if letter:
                phrase.add(letter)
                log.info("Letra confirmada: %s | frase: %s", letter, phrase.text)

        if shown_pred is None:
            overlay.text(shown, "Esperando manos...", 50, overlay.YELLOW, 1.0)
        elif shown_pred.confidence >= args.umbral:
            overlay.text(shown, f"{shown_pred.label} ({shown_pred.confidence:.0%}) | manos:{len(hands)}", 50,
                         overlay.GREEN, 1.0)
        else:
            overlay.text(shown, f"Baja confianza ({shown_pred.confidence:.0%})", 50, overlay.ORANGE, 1.0)
        overlay.text(shown, f"Frase: {phrase.text}", 95)
        cv2.imshow("Senas - estatico", shown)

        key = cv2.waitKey(1) & 0xFF
        action = action or {32: "ESPACIO", 8: "BACKSPACE", 13: "ENVIAR"}.get(key)
        if action:
            actions[action]()
        if key == ord("q"):
            log.info("Frase sin enviar al salir: %r", phrase.text)
            return


def run_dynamic(args, cam, tracker, speaker):
    import cv2

    clf, meta = choose_model("sequence", args.modelo)
    recognizer = SequenceRecognizer(clf, meta["feature_version"])
    buf = SequenceBuffer(min_hands=args.min_manos, require_pose=args.requiere_pose, warmup_seconds=1.5)
    last_pred = last_spoken_t = 0.0
    display, last_label = None, None

    for frame in cam.frames():
        now = time.time()
        shown, hands, torso = tracker.process(frame, args.espejo)
        ok = buf.push(hands, torso, now)
        if buf.full and now - last_pred >= args.cooldown:
            last_pred = now
            pred = recognizer.predict(buf.array())
            if pred.confidence >= args.umbral:
                display = pred
                if pred.label != last_label:
                    log.info("Gesto: %s (%.0f%%)", pred.label, pred.confidence * 100)
                    if speaker and now - last_spoken_t >= args.voz_cooldown:
                        speaker.say(pred.label)
                        last_spoken_t = now
                last_label = pred.label
                if args.reiniciar_buffer:
                    buf.clear()
        overlay.draw_landmarks(shown, hands)
        overlay.text(shown, f"Buffer {len(buf)}/{buf.length} | manos {len(hands)} | pose "
                            f"{'ok' if torso is not None else 'no'}", 35, overlay.GREEN if ok else overlay.RED, 0.8)
        overlay.text(shown, f"Detectado: {display.label} ({display.confidence:.0%})" if display else "Detectado: --",
                     110, overlay.GREEN if display else overlay.ORANGE)
        cv2.imshow("Senas - dinamico", shown)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            return


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tipo", choices=list(TASKS))
    p.add_argument("--modelo", help="Nombre en models/ (si se omite, menú)")
    p.add_argument("--umbral", type=float, default=0.5, help="Confianza mínima (softmax)")
    p.add_argument("--camara", type=int, default=0)
    p.add_argument("--dshow", action="store_true")
    p.add_argument("--ancho", type=int, default=640)
    p.add_argument("--alto", type=int, default=480)
    p.add_argument("--espejo", action=argparse.BooleanOptionalAction, default=True)
    g = p.add_argument_group("estático")
    g.add_argument("--cada", type=int, default=2, help="Predecir cada N frames")
    g.add_argument("--ventana", type=int, default=6, help="Predicciones en la ventana de consenso")
    g.add_argument("--votos", type=int, default=4, help="Votos mínimos para confirmar")
    g.add_argument("--cambio-min", type=float, default=1.5, help="Segundos mínimos entre letras")
    g.add_argument("--repetir", type=float, default=None,
                   help="Segundos manteniendo la seña para repetir la misma letra (por defecto: hay que soltar)")
    g.add_argument("--botones", choices=["cualquier-mano", "dos-manos"], default="cualquier-mano",
                   help="'dos-manos' evita que la mano que hace señas pulse botones")
    g.add_argument("--firebase", action="store_true", help="Enviar frases a Firebase (secrets/firebase_config.json)")
    g = p.add_argument_group("dinámico")
    g.add_argument("--min-manos", type=int, default=1, choices=[0, 1, 2])
    g.add_argument("--requiere-pose", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--reiniciar-buffer", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--cooldown", type=float, default=1.0, help="Segundos entre predicciones")
    g.add_argument("--voz", action="store_true", help="Leer en voz alta el gesto detectado")
    g.add_argument("--voz-cooldown", type=float, default=2.0)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    import cv2

    from senas.infrastructure.vision.camera import Camera
    from senas.infrastructure.vision.mediapipe_adapter import HandTracker

    publisher = speaker = None
    try:
        if args.firebase:
            from senas.infrastructure.firebase.publisher import (FirebaseAdminDatabase, FirebaseConfig,
                                                                 PhrasePublisher)
            cfg = FirebaseConfig.load(get_paths().firebase_config)
            publisher = PhrasePublisher(FirebaseAdminDatabase(cfg), cfg)
        if args.voz:
            from senas.infrastructure.speech import Speaker
            speaker = Speaker()
        cam_cfg = CameraConfig(args.camara, args.ancho, args.alto, args.dshow, args.espejo)
        dynamic = args.tipo == "dinamico"
        with Camera(cam_cfg) as cam, HandTracker(max_num_hands=2, with_pose=dynamic) as tracker:
            if dynamic:
                run_dynamic(args, cam, tracker, speaker)
            else:
                run_static(args, cam, tracker, publisher)
    except SenasError as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.info("Interrumpido")
    finally:
        cv2.destroyAllWindows()
        if publisher:
            publisher.close()
        if speaker:
            speaker.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
