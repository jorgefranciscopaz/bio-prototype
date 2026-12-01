"""Entidades y constantes del dominio: puntos de la mano y del torso.

No depende de MediaPipe: los adaptadores de infraestructura convierten los
resultados de MediaPipe a estas estructuras (arrays NumPy)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_HAND_LANDMARKS = 21
HAND_DIM = N_HAND_LANDMARKS * 3  # 63

WRIST = 0
INDEX_TIP = 8
MIDDLE_MCP = 9

# Índices de MediaPipe Pose: hombro izq., hombro der., cadera izq., cadera der.
TORSO_POSE_IDXS = (11, 12, 23, 24)


@dataclass(frozen=True)
class HandObservation:
    """Una mano detectada en un frame.

    points: (21, 3) float32 en coordenadas normalizadas de imagen (x, y en [0,1]; z relativa).
    handedness: "Left" | "Right" | None, tal como lo reporta el detector sobre la imagen procesada.
    """

    points: np.ndarray
    handedness: str | None = None
    score: float | None = None

    def index_tip_px(self, width: int, height: int) -> tuple[int, int]:
        tip = self.points[INDEX_TIP]
        return int(tip[0] * width), int(tip[1] * height)


def split_by_handedness(hands: list[HandObservation]):
    """Primera mano 'Left' y primera 'Right' (o None), como hacía el recolector dinámico."""
    left = next((h for h in hands if h.handedness == "Left"), None)
    right = next((h for h in hands if h.handedness == "Right"), None)
    return left, right
