import json

import numpy as np
import pandas as pd
import pytest

from senas.application.realtime import (DwellButtons, LetterConfirmer, Phrase, Prediction, SequenceBuffer,
                                        StaticRecognizer)
from senas.domain.features import FRAME_DIM, HAND_NORM_V1, static_features
from senas.domain.landmarks import HandObservation
from senas.infrastructure.firebase.publisher import FirebaseConfig, FirebaseConfigError, PhrasePublisher
from senas.ml.models import MLPClassifier
from senas.ml.nn.training import TrainConfig


def P(label, conf=0.9):
    return Prediction(label, conf)


# ---------------------------------------------------------------- confirmación de letras
def feed(c, seq, t0=0.0, dt=0.1):
    out = []
    for i, p in enumerate(seq):
        r = c.update(p, t0 + i * dt)
        if r:
            out.append(r)
    return out


def test_confirms_after_votes_and_min_change():
    c = LetterConfirmer(threshold=0.5, window=6, min_votes=4, min_change_seconds=1.5)
    # t=0..1.5 no puede confirmar todavía (min_change desde t=-inf ... primer intento permitido)
    assert feed(c, [P("A")] * 3) == []          # 3 votos < 4
    assert c.update(P("A"), 0.3) == "A"          # 4º voto


def test_single_spurious_prediction_is_ignored():
    c = LetterConfirmer(window=6, min_votes=4)
    seq = [P("A")] * 2 + [P("B")] + [P("A", 0.2)] * 3
    assert feed(c, seq) == []


def test_same_letter_requires_release_by_default():
    c = LetterConfirmer(window=4, min_votes=3, min_change_seconds=0.5, release_seconds=0.3)
    assert feed(c, [P("L")] * 30, dt=0.1) == ["L"]        # mantener no repite
    c2 = LetterConfirmer(window=4, min_votes=3, min_change_seconds=0.5, release_seconds=0.3)
    seq = [P("L")] * 4 + [None] * 5 + [P("L")] * 4      # soltar y volver
    assert feed(c2, seq, dt=0.1) == ["L", "L"]


def test_repeat_seconds_allows_double_letters_without_release():
    c = LetterConfirmer(window=4, min_votes=3, min_change_seconds=0.5, repeat_seconds=2.0)
    assert feed(c, [P("L")] * 30, dt=0.1) == ["L", "L"]


def test_low_confidence_never_confirms():
    c = LetterConfirmer(threshold=0.5)
    assert feed(c, [P("A", 0.49)] * 50) == []


def test_phrase_operations():
    ph = Phrase()
    for ch in "HOLA":
        ph.add(ch)
    ph.space(); ph.add("X"); ph.backspace(); ph.space()
    assert ph.take() == "HOLA" and ph.text == ""


# ---------------------------------------------------------------- botones
def hand_at(x, y):
    pts = np.full((21, 3), 0.5, dtype=np.float32)
    pts[8] = (x, y, 0)
    return HandObservation(pts)


def test_button_layout_matches_original_geometry():
    lay = DwellButtons().layout(640, 480)
    # Valores de get_virtual_buttons() de predecir_en_tiempo_real.py para 640x480
    assert lay == {"ENVIAR": (435, 127, 620, 192), "BACKSPACE": (435, 207, 620, 272),
                   "ESPACIO": (435, 287, 620, 352)}


def test_dwell_and_cooldown():
    b = DwellButtons()
    x1, y1, x2, y2 = b.layout(640, 480)["BACKSPACE"]
    hands = [hand_at((x1 + 5) / 640, (y1 + 5) / 480)]
    name, idx = b.hit(hands, 640, 480)
    assert (name, idx) == ("BACKSPACE", 0)
    assert b.update(name, 0.0)[0] is None
    assert b.update(name, 0.5)[0] is None
    assert b.update(name, 0.8)[0] == "BACKSPACE"
    assert b.update(name, 0.9)[0] is None   # vuelve a empezar la permanencia
    assert b.update(name, 1.66)[0] is None  # permanencia cumplida pero en cooldown (0.9 s)
    assert b.update(name, 1.71)[0] == "BACKSPACE"


def test_two_hands_mode_ignores_single_hand():
    b = DwellButtons(require_two_hands=True)
    x1, y1, *_ = b.layout(640, 480)["ENVIAR"]
    one = [hand_at((x1 + 5) / 640, (y1 + 5) / 480)]
    assert b.hit(one, 640, 480) == (None, None)
    assert b.hit(one + [hand_at(0.1, 0.1)], 640, 480)[0] == "ENVIAR"


# ---------------------------------------------------------------- reconocedor estático
class _StubModel:
    """Confianza fija por mano según su coordenada x de la muñeca (prueba solo la selección)."""
    classes = ["A", "B"]

    def predict_proba(self, X):
        return np.array([[0.8, 0.2] if row[0] < 0.5 else [0.05, 0.95] for row in X])


def test_static_recognizer_picks_most_confident_hand_and_excludes():
    from senas.domain.features import HAND_RAW_V1

    rec = StaticRecognizer(_StubModel(), HAND_RAW_V1)
    a, b = np.full((21, 3), 0.2, np.float32), np.full((21, 3), 0.7, np.float32)
    hands = [HandObservation(a), HandObservation(b)]
    pred = rec.predict(hands)
    assert (pred.label, pred.hand_index, pred.confidence) == ("B", 1, 0.95)
    assert rec.predict(hands, exclude={0, 1}) is None
    assert rec.predict(hands, exclude={1}) == Prediction("A", 0.8, 0)


# ---------------------------------------------------------------- buffer de secuencias
def two_hands():
    pts = np.random.default_rng(0).uniform(0.3, 0.7, (21, 3)).astype(np.float32)
    return [HandObservation(pts, "Left"), HandObservation(pts + 0.01, "Right")]


TORSO = np.array([[0.3, 0.5, 0], [0.7, 0.5, 0], [0.35, 0.9, 0], [0.65, 0.9, 0]], np.float32)


def test_sequence_buffer_warmup_fill_and_contiguity():
    buf = SequenceBuffer(length=5, warmup_seconds=1.0)
    assert not buf.push(two_hands(), TORSO, 0.0)          # warmup
    for i in range(4):
        assert buf.push(two_hands(), TORSO, 1.0 + i * 0.03)
    assert not buf.push([], TORSO, 1.2)                    # frame inválido vacía el buffer
    assert len(buf) == 0
    for i in range(5):
        buf.push(two_hands(), TORSO, 1.3 + i * 0.03)
    assert buf.full and buf.array().shape == (5, FRAME_DIM)


def test_sequence_buffer_pose_optional():
    buf = SequenceBuffer(length=2, require_pose=False, warmup_seconds=0)
    assert buf.push(two_hands(), None, 0.0)
    assert not SequenceBuffer(length=2, warmup_seconds=0).push(two_hands(), None, 0.0)


# ---------------------------------------------------------------- Firebase (doble de prueba)
class FakeDB:
    def __init__(self, fail_times=0):
        self.calls, self.fail_times = [], fail_times

    def set(self, path, value):
        if self.fail_times:
            self.fail_times -= 1
            raise ConnectionError("sin red")
        self.calls.append(("set", path, value))

    def push(self, path, value):
        self.calls.append(("push", path, value))


def write_cfg(tmp_path, paths):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps({"serviceAccountPath": "secrets/x.json", "databaseURL": "https://x", "paths": paths}))
    return p


def test_firebase_config_accepts_real_file_keys(tmp_path):
    cfg = FirebaseConfig.load(write_cfg(tmp_path, {"oracionActual": "a", "ultimaEnviada": "b", "historial": "c"}))
    assert (cfg.live_path, cfg.last_path, cfg.history_path) == ("a", "b", "c")
    assert cfg.service_account.is_absolute()


def test_firebase_config_rejects_unknown_or_missing(tmp_path):
    with pytest.raises(FirebaseConfigError):
        FirebaseConfig.load(write_cfg(tmp_path, {"oracion": "a", "ultimaEnviada": "b", "historial": "c"}))
    with pytest.raises(FirebaseConfigError):
        FirebaseConfig.load(write_cfg(tmp_path, {"oracionActual": "a"}))


def test_publisher_writes_same_three_paths_and_drains_on_close(tmp_path):
    cfg = FirebaseConfig.load(write_cfg(tmp_path, {"live": "l", "last": "u", "history": "h"}))
    db = FakeDB(fail_times=1)
    pub = PhrasePublisher(db, cfg)
    payload = pub.publish("HOLA")
    pub.publish("ADIOS")
    pub.close()
    assert db.calls[:3] == [("set", "l", "HOLA"), ("set", "u", payload), ("push", "h", payload)]
    assert [c[2] for c in db.calls if c[1] == "l"] == ["HOLA", "ADIOS"]  # la última frase no se pierde
    assert pub.failed == 0


# ---------------------------------------------------------------- CLI de punta a punta (sin cámara)
def test_train_cli_end_to_end_and_prediction_parser(tmp_path, monkeypatch):
    from senas.interfaces.cli import entrenar, predecir
    from senas.ml import registry
    from senas.ml.datasets import STATIC_COLUMNS, static_frame

    monkeypatch.setenv("SENAS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SENAS_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("SENAS_REPORTS_DIR", str(tmp_path / "reports"))
    rng = np.random.default_rng(0)
    protos = {c: rng.uniform(0.3, 0.7, (21, 3)) for c in "ABC"}
    (tmp_path / "data" / "static").mkdir(parents=True)
    for u in ("u1", "u2", "u3"):
        frames = []
        for c, pts in protos.items():
            X = pts + rng.normal(0, 0.01, (40, 21, 3))
            frames.append(static_frame([c] * 40, u, f"{u}_20251015_000000", np.arange(40), X))
        pd.concat(frames).to_csv(tmp_path / "data" / "static" / f"{u}_20251015_000000.csv", index=False)

    common = ["--epocas", "30", "--paciencia", "5"]
    assert entrenar.main(["evaluar", "--modelo", "mlp", *common]) == 0
    report = json.loads(next((tmp_path / "reports").glob("*.json")).read_text())
    assert report["results"][0]["protocol"] == "leave-one-user-out"
    assert report["results"][0]["mean_accuracy"] > 0.9
    assert entrenar.main(["entrenar", "--nombre", "t1", *common]) == 0
    clf, meta = registry.load_model(tmp_path / "models" / "t1", expected_task="static")
    assert meta["classes"] == ["A", "B", "C"] and meta["feature_version"] == HAND_NORM_V1

    args = predecir.build_parser().parse_args(["dinamico", "--no-requiere-pose", "--no-reiniciar-buffer"])
    assert args.requiere_pose is False and args.reiniciar_buffer is False  # F5 corregido
