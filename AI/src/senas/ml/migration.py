"""Lectura de los formatos CSV heredados para migrarlos al esquema único.

Solo lo usa ``scripts/migrar_datasets.py``. Los archivos originales nunca se
modifican. Formatos reconocidos (auditoría A2/A3):

- ``personalizado``: carpeta ``<usuario>_<AAAAMMDD>_<HHMMSS>/<LETRA>.csv`` con cabecera
  ``label,x0..x20,y0..y20,z0..z20``. OJO: la cabecera NO describe los datos; los
  valores están intercalados x,y,z por punto (``guardar_landmarks``).
- ``personalizado_legado``: misma carpeta sin fecha y cabecera ``label,0..62``
  (``KarlaBueso/``). Se pone en cuarentena: sesión incompleta y sin fecha.
- ``sin_cabecera``: 63 valores + etiqueta al final (``recolectar_estatico.py``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from senas.domain.errors import DatasetError
from senas.domain.features import EPS, hand_scale
from senas.domain.landmarks import HAND_DIM
from senas.ml.datasets import static_frame

SESSION_RE = re.compile(r"^(?P<user>.+?)_(?P<date>\d{8})_(?P<time>\d{6})$")


@dataclass
class MigrationReport:
    source: str
    rows_in: int = 0
    rows_out: int = 0
    rejected: dict[str, int] = field(default_factory=dict)

    def reject(self, reason: str, n: int) -> None:
        if n:
            self.rejected[reason] = self.rejected.get(reason, 0) + int(n)


def parse_session_dir(name: str) -> tuple[str, str, int] | None:
    """'JorgePaz_20251015_175353' -> ('JorgePaz', nombre, inicio_ms). None si no tiene fecha."""
    m = SESSION_RE.match(name)
    if not m:
        return None
    start = datetime.strptime(m["date"] + m["time"], "%Y%m%d%H%M%S")
    return m["user"], name, int(start.timestamp() * 1000)


def read_legacy_static(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (labels, valores (N,63)) para cualquiera de los formatos heredados."""
    with open(path, encoding="utf-8") as fh:
        first = fh.readline().strip().split(",")
    if first and first[0] == "label":
        df = pd.read_csv(path, dtype={"label": str})
        if df.shape[1] != HAND_DIM + 1:
            raise DatasetError(f"{path}: {df.shape[1] - 1} features (se esperaban {HAND_DIM})")
        return df["label"].to_numpy(str), df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    df = pd.read_csv(path, header=None, dtype={HAND_DIM: str})
    if df.shape[1] != HAND_DIM + 1:
        raise DatasetError(f"{path}: {df.shape[1] - 1} features (se esperaban {HAND_DIM})")
    return df.iloc[:, -1].to_numpy(str), df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)


def clean_rows(labels: np.ndarray, values: np.ndarray, report: MigrationReport):
    """Rechaza filas corruptas y duplicados exactos; registra cada motivo."""
    report.rows_in += len(labels)
    keep = np.isfinite(values).all(axis=1)
    report.reject("valores no finitos", (~keep).sum())
    lab_ok = np.array([bool(str(l).strip()) and str(l) != "nan" for l in labels], dtype=bool)
    report.reject("etiqueta vacía", (keep & ~lab_ok).sum())
    keep &= lab_ok
    scale = np.zeros(len(values), dtype=np.float32)
    scale[keep] = hand_scale(values[keep].reshape(-1, 21, 3))
    degenerate = keep & (scale < EPS)
    report.reject("mano degenerada (muñeca = MCP medio)", degenerate.sum())
    keep &= ~degenerate
    dup = pd.DataFrame(values).duplicated().to_numpy() & keep
    report.reject("duplicado exacto", dup.sum())
    keep &= ~dup
    report.rows_out += int(keep.sum())
    return labels[keep], values[keep]


def migrate_session_dir(session_dir: Path, report: MigrationReport) -> pd.DataFrame:
    parsed = parse_session_dir(session_dir.name)
    if parsed is None:
        raise DatasetError(f"{session_dir.name}: carpeta sin fecha (formato legado, va a cuarentena)")
    user, session, start_ms = parsed
    parts = []
    for csv in sorted(session_dir.glob("*.csv")):
        labels, values = read_legacy_static(csv)
        mismatch = labels != csv.stem
        report.reject("etiqueta distinta al nombre del archivo", mismatch.sum())
        labels, values = clean_rows(labels[~mismatch], values[~mismatch], report)
        if len(labels):
            # Sin timestamp por fila en el formato heredado: se registra el inicio de sesión.
            parts.append(static_frame(labels, user, session, np.full(len(labels), start_ms), values))
    if not parts:
        raise DatasetError(f"{session_dir.name}: sin filas válidas")
    return pd.concat(parts, ignore_index=True)


def migrate_flat_dir(folder: Path, user: str, report: MigrationReport) -> pd.DataFrame:
    """Carpeta con un CSV sin cabecera por clase (usuario y sesión desconocidos)."""
    parts = []
    for csv in sorted(folder.glob("*.csv")):
        labels, values = read_legacy_static(csv)
        labels, values = clean_rows(labels, values, report)
        if len(labels):
            ts = int(csv.stat().st_mtime * 1000)  # única marca temporal real disponible
            parts.append(static_frame(labels, user, f"{user}_{folder.name}", np.full(len(labels), ts), values))
    if not parts:
        raise DatasetError(f"{folder}: sin filas válidas")
    return pd.concat(parts, ignore_index=True)


def migrate_sequence_dir(folder: Path, user: str, report: MigrationReport) -> pd.DataFrame:
    """Carpeta de secuencias sin cabecera (6480 valores + etiqueta) -> esquema de secuencias.

    Los archivos con otra dimensión (p. ej. ``meses/``: 45 x 126, versión anterior sin
    torso ni contexto) se rechazan con DatasetError: no se rellenan.
    """
    from senas.domain.features import SEQUENCE_DIMS, SEQ_RAW_V1
    from senas.ml.datasets import SEQUENCE_COLUMNS

    dim = SEQUENCE_DIMS[SEQ_RAW_V1]
    parts = []
    for csv in sorted(folder.glob("*.csv")):
        df = pd.read_csv(csv, header=None, dtype={dim: str}, low_memory=False)
        if df.shape[1] != dim + 1:
            raise DatasetError(f"{csv.name}: {df.shape[1] - 1} features por secuencia (se esperaban {dim})")
        labels = df.iloc[:, -1].to_numpy(str)
        values = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
        report.rows_in += len(df)
        keep = np.isfinite(values).all(axis=1)
        report.reject("valores no finitos", (~keep).sum())
        dup = pd.DataFrame(values).duplicated().to_numpy() & keep
        report.reject("duplicado exacto", dup.sum())
        keep &= ~dup
        report.rows_out += int(keep.sum())
        if not keep.any():
            continue
        out = pd.DataFrame(values[keep], columns=SEQUENCE_COLUMNS[4:])
        out.insert(0, "timestamp_ms", int(csv.stat().st_mtime * 1000))
        out.insert(0, "session_id", f"{user}_{folder.name}")
        out.insert(0, "user_id", user)
        out.insert(0, "label", labels[keep])
        parts.append(out)
    if not parts:
        raise DatasetError(f"{folder}: sin secuencias válidas")
    return pd.concat(parts, ignore_index=True)
