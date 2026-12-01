"""Esquema único de datos, carga y validación.

Esquema estático (un CSV por sesión, en ``data/static/``)::

    label,user_id,session_id,timestamp_ms,lm0_x,lm0_y,lm0_z,...,lm20_z

Se guardan los landmarks CRUDOS (coordenadas de imagen). La normalización es
responsabilidad de ``senas.domain.features`` y queda fijada por la versión de
features del modelo, de modo que el mismo archivo sirve para cualquier versión.

Esquema de secuencias (``data/dynamic/``)::

    label,user_id,session_id,timestamp_ms,f0,...,f6479     (45 frames x 144)
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from senas.domain.errors import DatasetError
from senas.domain.features import FRAME_DIM, SEQ_LEN
from senas.domain.landmarks import N_HAND_LANDMARKS

META_COLUMNS = ["label", "user_id", "session_id", "timestamp_ms"]
LANDMARK_COLUMNS = [f"lm{i}_{a}" for i in range(N_HAND_LANDMARKS) for a in "xyz"]
STATIC_COLUMNS = META_COLUMNS + LANDMARK_COLUMNS
SEQUENCE_COLUMNS = META_COLUMNS + [f"f{i}" for i in range(SEQ_LEN * FRAME_DIM)]

_ID_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


def validate_identifier(value: str, what: str) -> str:
    """Identificadores (usuario, sesión, etiqueta de archivo) seguros para rutas."""
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise DatasetError(f"{what} inválido: {value!r} (solo letras, números, '_' y '-')")
    return value


@dataclass
class Dataset:
    X: np.ndarray          # (N, D) float32
    y: np.ndarray          # (N,) str
    users: np.ndarray      # (N,) str
    sessions: np.ndarray   # (N,) str
    files: list[Path]

    def __len__(self) -> int:
        return len(self.y)

    @property
    def classes(self) -> list[str]:
        return sorted(set(self.y.tolist()))

    def subset(self, mask: np.ndarray) -> "Dataset":
        return Dataset(self.X[mask], self.y[mask], self.users[mask], self.sessions[mask], self.files)

    def summary(self) -> dict:
        return {
            "samples": int(len(self)),
            "features": int(self.X.shape[1]),
            "users": int(len(set(self.users.tolist()))),
            "sessions": int(len(set(self.sessions.tolist()))),
            "classes": self.classes,
            "fingerprint": fingerprint(self.files),
        }


def _load(files, columns: list[str]) -> Dataset:
    files = sorted(Path(f) for f in files)
    if not files:
        raise DatasetError("No se proporcionó ningún archivo de datos")
    frames = []
    for f in files:
        df = pd.read_csv(f, dtype={"label": str, "user_id": str, "session_id": str})
        if list(df.columns) != columns:
            raise DatasetError(f"{f.name}: cabecera fuera de esquema (columnas={len(df.columns)}, "
                               f"esperadas={len(columns)}). ¿Falta migrar con scripts/migrar_datasets.py?")
        if df.empty:
            raise DatasetError(f"{f.name}: archivo sin filas")
        values = df[columns[len(META_COLUMNS):]].to_numpy(np.float32)
        bad = ~np.isfinite(values).all(axis=1)
        if bad.any():
            raise DatasetError(f"{f.name}: {int(bad.sum())} fila(s) con valores no numéricos o no finitos "
                               f"(primera fila de datos {int(np.flatnonzero(bad)[0]) + 2})")
        if df[META_COLUMNS[:3]].isna().any().any():
            raise DatasetError(f"{f.name}: hay filas sin label/user_id/session_id")
        frames.append((df, values))
    return Dataset(
        X=np.vstack([v for _, v in frames]),
        y=np.concatenate([d["label"].to_numpy(str) for d, _ in frames]),
        users=np.concatenate([d["user_id"].to_numpy(str) for d, _ in frames]),
        sessions=np.concatenate([d["session_id"].to_numpy(str) for d, _ in frames]),
        files=files,
    )


def load_static(files) -> Dataset:
    return _load(files, STATIC_COLUMNS)


def load_sequences(files) -> Dataset:
    return _load(files, SEQUENCE_COLUMNS)


def static_frame(label, user_id, session_id, timestamps_ms, points) -> pd.DataFrame:
    """Construye un DataFrame en el esquema estático a partir de landmarks (N, 21, 3) o (N, 63)."""
    pts = np.asarray(points, dtype=np.float32).reshape(len(timestamps_ms), -1)
    if pts.shape[1] != len(LANDMARK_COLUMNS):
        raise DatasetError(f"Se esperaban {len(LANDMARK_COLUMNS)} valores por muestra; llegaron {pts.shape[1]}")
    df = pd.DataFrame(pts, columns=LANDMARK_COLUMNS)
    df.insert(0, "timestamp_ms", np.asarray(timestamps_ms, dtype=np.int64))
    df.insert(0, "session_id", session_id)
    df.insert(0, "user_id", user_id)
    df.insert(0, "label", label if np.ndim(label) else str(label))
    return df


def append_rows(path: Path, df: pd.DataFrame, columns: list[str]) -> None:
    """Añade filas a un CSV del esquema; escribe cabecera solo si el archivo es nuevo."""
    if list(df.columns) != columns:
        raise DatasetError("El DataFrame no respeta el esquema")
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    if not new:
        with open(path, encoding="utf-8") as fh:
            header = fh.readline().strip().split(",")
        if header != columns:
            raise DatasetError(f"{path.name} existe con otro esquema; no se mezclan formatos")
    df.to_csv(path, mode="a", header=new, index=False, float_format="%.7g")


def fingerprint(files) -> str:
    """SHA-256 de los archivos (nombre + contenido) para registrar la procedencia."""
    h = hashlib.sha256()
    for f in sorted(Path(p) for p in files):
        h.update(f.name.encode())
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def duplicate_fraction(X: np.ndarray, decimals: int = 3) -> float:
    if len(X) == 0:
        return 0.0
    return float(pd.DataFrame(np.round(X, decimals)).duplicated().mean())
