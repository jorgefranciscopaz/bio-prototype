"""Servicios de reconocimiento en tiempo real, independientes de la interfaz.

Los usan el escritorio (``interfaces/cli/predecir.py``) y la API. No conocen
OpenCV, MediaPipe ni Firebase: reciben ``HandObservation`` / arrays y el tiempo
actual como argumento (para poder probarlos de forma determinista).
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from senas.domain.features import FRAME_DIM, SEQ_LEN, frame_features, hand_features, sequence_features
from senas.domain.landmarks import HandObservation, split_by_handedness
from senas.ml.models import MLPClassifier


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    hand_index: int = 0


# ----------------------------------------------------------------- clasificación
class StaticRecognizer:
    """Clasifica cada mano detectada (el modelo estático es de una mano) y devuelve la
    de mayor confianza; equivale a los candidatos 'hand_i' del predictor antiguo."""

    def __init__(self, model: MLPClassifier, feature_version: str):
        self.model, self.feature_version = model, feature_version

    def predict(self, hands: list[HandObservation], exclude: set[int] = frozenset()) -> Prediction | None:
        idx = [i for i in range(min(len(hands), 2)) if i not in exclude]
        if not idx:
            return None
        X = np.stack([hand_features(hands[i].points, self.feature_version) for i in idx])
        probs = self.model.predict_proba(X)
        best = int(probs.max(axis=1).argmax())
        k = int(probs[best].argmax())
        return Prediction(self.model.classes[k], float(probs[best, k]), idx[best])


class SequenceRecognizer:
    def __init__(self, model: MLPClassifier, feature_version: str):
        self.model, self.feature_version = model, feature_version

    def predict(self, frames: np.ndarray) -> Prediction:
        probs = self.model.predict_proba(sequence_features(frames, self.feature_version)[None])[0]
        k = int(probs.argmax())
        return Prediction(self.model.classes[k], float(probs[k]))


# ----------------------------------------------------------------- confirmación
class LetterConfirmer:
    """Confirma letras por consenso temporal (auditoría F7).

    Una letra se confirma cuando, entre las últimas ``window`` predicciones, al menos
    ``min_votes`` son esa letra con confianza >= ``threshold``, y han pasado
    ``min_change_seconds`` desde la última confirmación (como el original).
    Para repetir la misma letra hay que "soltar" (``release_seconds`` sin predicción
    confiable, como el original) o, si ``repeat_seconds`` no es None, mantenerla ese tiempo
    (permite escribir "LL" sin retirar la mano).
    """

    def __init__(self, threshold=0.5, window=6, min_votes=4, min_change_seconds=1.5,
                 release_seconds=0.3, repeat_seconds: float | None = None):
        if min_votes > window:
            raise ValueError("min_votes no puede superar window")
        self.threshold, self.min_votes = threshold, min_votes
        self.min_change, self.release, self.repeat = min_change_seconds, release_seconds, repeat_seconds
        self._votes: deque = deque(maxlen=window)
        self.last_confirmed: str | None = None
        self._last_time = -np.inf
        self._last_confident = -np.inf

    def reset(self, now: float) -> None:
        self._votes.clear()
        self.last_confirmed = None
        self._last_time = now

    def update(self, pred: Prediction | None, now: float) -> str | None:
        confident = pred is not None and pred.confidence >= self.threshold
        self._votes.append(pred.label if confident else None)
        if confident:
            self._last_confident = now
        elif now - self._last_confident > self.release:
            self.last_confirmed = None
        counts = Counter(v for v in self._votes if v is not None)
        if not counts:
            return None
        label, votes = counts.most_common(1)[0]
        if votes < self.min_votes or now - self._last_time <= self.min_change:
            return None
        if label == self.last_confirmed and (self.repeat is None or now - self._last_time < self.repeat):
            return None
        self.last_confirmed, self._last_time = label, now
        self._votes.clear()
        return label


@dataclass
class Phrase:
    text: str = ""

    def add(self, letter: str) -> None:
        self.text += letter

    def space(self) -> None:
        self.text += " "

    def backspace(self) -> None:
        self.text = self.text[:-1]

    def take(self) -> str:
        """Devuelve la frase final (sin espacios extremos) y la reinicia."""
        final, self.text = self.text.strip(), ""
        return final


# ----------------------------------------------------------------- botones virtuales
BUTTONS = ("ENVIAR", "BACKSPACE", "ESPACIO")


@dataclass
class DwellButtons:
    """Botones por permanencia del índice (mismas medidas y tiempos que el original).

    ``require_two_hands=True`` solo activa los botones si hay dos manos en escena, para
    que la mano que hace las señas no los dispare por accidente (auditoría F6).
    """

    button_w: int = 185
    button_h: int = 65
    margin: int = 20
    gap: int = 15
    dwell: float = 0.75
    cooldown: float = 0.90
    require_two_hands: bool = False
    hover: str | None = field(default=None, init=False)
    hover_start: float = field(default=0.0, init=False)
    last_trigger: float = field(default=-np.inf, init=False)

    def layout(self, w: int, h: int) -> dict[str, tuple[int, int, int, int]]:
        x1, x2 = w - self.button_w - self.margin, w - self.margin
        y0 = (h - (self.button_h * 3 + self.gap * 2)) // 2
        return {name: (x1, y0 + i * (self.button_h + self.gap), x2, y0 + i * (self.button_h + self.gap) + self.button_h)
                for i, name in enumerate(BUTTONS)}

    def hit(self, hands: list[HandObservation], w: int, h: int) -> tuple[str | None, int | None]:
        """Botón bajo algún índice y qué mano lo señala."""
        if not hands or (self.require_two_hands and len(hands) < 2):
            return None, None
        for i, hand in enumerate(hands[:2]):
            px, py = hand.index_tip_px(w, h)
            for name, (x1, y1, x2, y2) in self.layout(w, h).items():
                if x1 <= px <= x2 and y1 <= py <= y2:
                    return name, i
        return None, None

    def update(self, button: str | None, now: float) -> tuple[str | None, float]:
        """Devuelve (acción disparada o None, progreso 0..1 del botón actual)."""
        if button is None:
            self.hover = None
            return None, 0.0
        if button != self.hover:
            self.hover, self.hover_start = button, now
            return None, 0.0
        elapsed = now - self.hover_start
        if elapsed >= self.dwell and now - self.last_trigger >= self.cooldown:
            self.last_trigger, self.hover = now, None
            return button, 0.0
        return None, min(elapsed / self.dwell, 1.0)


# ----------------------------------------------------------------- secuencias
class SequenceBuffer:
    """Ventana de frames para captura Y predicción dinámica (misma regla en ambas).

    A diferencia del código antiguo, un frame inválido (sin manos suficientes o sin pose)
    VACÍA el buffer: así cada secuencia es contigua en el tiempo (auditoría M8).
    """

    def __init__(self, length: int = SEQ_LEN, min_hands: int = 1, require_pose: bool = True,
                 warmup_seconds: float = 1.5):
        self.length, self.min_hands, self.require_pose, self.warmup = length, min_hands, require_pose, warmup_seconds
        self._frames: deque = deque(maxlen=length)
        self._start: float | None = None

    def __len__(self) -> int:
        return len(self._frames)

    @property
    def full(self) -> bool:
        return len(self._frames) == self.length

    def push(self, hands: list[HandObservation], torso, now: float) -> bool:
        """Añade el frame si es válido. Devuelve si fue aceptado."""
        if self._start is None:
            self._start = now
        left, right = split_by_handedness(hands)
        vec, ok_pose = frame_features(left.points if left else None, right.points if right else None, torso)
        n_hands = int(left is not None) + int(right is not None)
        valid = (now - self._start >= self.warmup and n_hands >= self.min_hands
                 and (ok_pose or not self.require_pose))
        if not valid:
            self._frames.clear()
            return False
        self._frames.append(vec)
        return True

    def array(self) -> np.ndarray:
        if not self.full:
            raise ValueError("El buffer no está lleno")
        out = np.stack(self._frames)
        assert out.shape == (self.length, FRAME_DIM)
        return out

    def clear(self) -> None:
        self._frames.clear()
