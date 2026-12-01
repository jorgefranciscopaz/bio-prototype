"""Extracción de características: ÚNICA fuente de verdad.

Captura, entrenamiento, evaluación, predicción local y API usan estas funciones.
Todas operan sobre arrays NumPy (no conocen MediaPipe, OpenCV ni Flask).

Versiones de features (se guardan en los metadatos de cada modelo y la inferencia
exige que coincidan):

- ``hand-raw-v1``  63 valores: x,y,z intercalados por punto, en coordenadas de imagen.
                   Es el formato de todos los modelos históricos (.pkl).
- ``hand-norm-v1`` 63 valores: se resta la muñeca y se divide por la distancia
                   (plano x,y) muñeca -> MCP del dedo medio. Invariante a la
                   traslación y a la escala. Es la que midió la auditoría (§8.1).
- ``seq-raw-v1``   secuencia de 45 frames x 144 (mano izq. 63 | mano der. 63 |
                   torso 12 | contexto 6), igual que ``recolectar_dinamico.py``.
"""
from __future__ import annotations

import numpy as np

from .errors import FeatureError
from .landmarks import HAND_DIM, MIDDLE_MCP, N_HAND_LANDMARKS, WRIST

EPS = 1e-6

HAND_RAW_V1 = "hand-raw-v1"
HAND_NORM_V1 = "hand-norm-v1"
SEQ_RAW_V1 = "seq-raw-v1"

STATIC_FEATURE_DIMS = {HAND_RAW_V1: HAND_DIM, HAND_NORM_V1: HAND_DIM}
DEFAULT_STATIC_FEATURES = HAND_NORM_V1

TORSO_DIM = 12
CONTEXT_DIM = 6
FRAME_DIM = 2 * HAND_DIM + TORSO_DIM + CONTEXT_DIM  # 144
SEQ_LEN = 45
SEQUENCE_DIMS = {SEQ_RAW_V1: SEQ_LEN * FRAME_DIM}  # 6480


# ---------------------------------------------------------------- validación
def as_hand_points(points) -> np.ndarray:
    """Valida y devuelve una mano como (21, 3) float32. Acepta (21,3) o (63,) intercalado."""
    arr = np.asarray(points, dtype=np.float32)
    if arr.shape == (HAND_DIM,):
        arr = arr.reshape(N_HAND_LANDMARKS, 3)
    if arr.shape != (N_HAND_LANDMARKS, 3):
        raise FeatureError(f"Una mano debe tener forma (21, 3) o (63,); llegó {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise FeatureError("La mano contiene valores no finitos (NaN/inf)")
    return arr


def as_hand_batch(X) -> np.ndarray:
    """Valida un lote de manos y devuelve (N, 21, 3) float32."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] == HAND_DIM:
        arr = arr.reshape(-1, N_HAND_LANDMARKS, 3)
    if arr.ndim != 3 or arr.shape[1:] != (N_HAND_LANDMARKS, 3):
        raise FeatureError(f"Un lote de manos debe ser (N, 63) o (N, 21, 3); llegó {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise FeatureError("El lote contiene valores no finitos (NaN/inf)")
    return arr


def hand_scale(batch: np.ndarray) -> np.ndarray:
    """Distancia en el plano x,y entre la muñeca y el MCP medio, por mano: (N,)."""
    return np.linalg.norm(batch[:, MIDDLE_MCP, :2] - batch[:, WRIST, :2], axis=1)


# ---------------------------------------------------------------- estático
def normalize_hands(batch) -> np.ndarray:
    """Resta la muñeca y escala por ‖p9 − p0‖ (x,y). Falla si alguna mano es degenerada."""
    batch = as_hand_batch(batch)
    scale = hand_scale(batch)
    bad = np.flatnonzero(scale < EPS)
    if bad.size:
        raise FeatureError(f"{bad.size} mano(s) degeneradas (muñeca y MCP medio coinciden), p. ej. índice {bad[0]}")
    centered = batch - batch[:, WRIST:WRIST + 1, :]
    return centered / scale[:, None, None]


def static_features(X, version: str = DEFAULT_STATIC_FEATURES) -> np.ndarray:
    """Lote de manos -> matriz de features (N, 63) según la versión pedida."""
    if version == HAND_RAW_V1:
        return as_hand_batch(X).reshape(-1, HAND_DIM)
    if version == HAND_NORM_V1:
        return normalize_hands(X).reshape(-1, HAND_DIM).astype(np.float32)
    raise FeatureError(f"Versión de features estáticas desconocida: {version!r}")


def hand_features(points, version: str = DEFAULT_STATIC_FEATURES) -> np.ndarray:
    """Una mano -> vector (63,). Idéntico a ``static_features`` sobre un lote de 1."""
    return static_features(as_hand_points(points)[None], version)[0]


def feature_dim(version: str) -> int:
    if version in STATIC_FEATURE_DIMS:
        return STATIC_FEATURE_DIMS[version]
    if version in SEQUENCE_DIMS:
        return SEQUENCE_DIMS[version]
    raise FeatureError(f"Versión de features desconocida: {version!r}")


# ---------------------------------------------------------------- dinámico
def frame_features(left=None, right=None, torso=None) -> tuple[np.ndarray, bool]:
    """Vector de 144 por frame para secuencias (formato ``seq-raw-v1``).

    left/right: (21,3) o None (mano ausente -> ceros). torso: (4,3) con hombros y
    caderas [LS, RS, LH, RH] o None. Devuelve (vector, pose_valida).
    Reproduce exactamente la lógica de ``recolectar_dinamico.py``.
    """
    zeros = np.zeros(HAND_DIM, dtype=np.float32)
    lv = as_hand_points(left).reshape(-1) if left is not None else zeros
    rv = as_hand_points(right).reshape(-1) if right is not None else zeros

    if torso is None:
        torso_vec = np.zeros(TORSO_DIM, dtype=np.float32)
        context = np.zeros(CONTEXT_DIM, dtype=np.float32)
        return np.concatenate([lv, rv, torso_vec, context]).astype(np.float32), False

    t = np.asarray(torso, dtype=np.float32)
    if t.shape != (4, 3) or not np.all(np.isfinite(t)):
        raise FeatureError(f"El torso debe ser (4, 3) finito; llegó {t.shape}")
    center = t.mean(axis=0)
    shoulders = float(np.linalg.norm(t[1] - t[0]))
    ok_pose = shoulders > EPS

    def rel(hand_vec, present):
        if not present or not ok_pose:
            return np.zeros(3, dtype=np.float32)
        return (hand_vec[0:3] - center) / (shoulders + EPS)

    context = np.concatenate([rel(lv, left is not None), rel(rv, right is not None)])
    return np.concatenate([lv, rv, t.reshape(-1), context]).astype(np.float32), ok_pose


def sequence_features(frames, version: str = SEQ_RAW_V1) -> np.ndarray:
    """Secuencia (T, 144) -> vector plano. Exige T y dimensión exactas (sin relleno)."""
    arr = np.asarray(frames, dtype=np.float32)
    if version != SEQ_RAW_V1:
        raise FeatureError(f"Versión de secuencia desconocida: {version!r}")
    if arr.shape != (SEQ_LEN, FRAME_DIM):
        raise FeatureError(f"La secuencia debe ser ({SEQ_LEN}, {FRAME_DIM}); llegó {arr.shape}")
    return arr.reshape(-1)
