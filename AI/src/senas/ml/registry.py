"""Persistencia segura de modelos: ``weights.npz`` (sin pickle) + ``meta.json``.

Estructura de un modelo::

    models/<nombre>/
        weights.npz   W0,b0,...,scaler_mean,scaler_std   (np.load con allow_pickle=False)
        meta.json     formato, tipo, capas, clases, versión de features, configuración
                      de entrenamiento, métricas, huella del dataset, versiones

La carga valida todo y falla con ``ModelCompatibilityError``; nunca adapta
dimensiones en silencio (auditoría M7).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from senas.domain.errors import ModelCompatibilityError
from senas.domain.features import feature_dim

from .models import MLPClassifier, Standardizer
from .nn.network import MLP
from .nn.training import TrainConfig

FORMAT_VERSION = 1
_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


def validate_model_name(name: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ModelCompatibilityError(f"Nombre de modelo inválido: {name!r}")
    return name


def save_model(clf: MLPClassifier, directory: Path, feature_version: str, task: str,
               metrics: dict | None = None, dataset: dict | None = None) -> Path:
    if clf.net is None:
        raise ValueError("No se puede guardar un modelo sin entrenar")
    if clf.net.input_dim != feature_dim(feature_version):
        raise ModelCompatibilityError("La entrada de la red no coincide con la versión de features")
    validate_model_name(directory.name)
    directory.mkdir(parents=True, exist_ok=False)
    arrays = {f"p{i}": p for i, p in enumerate(clf.net.params)}
    arrays.update(scaler_mean=clf.scaler.mean, scaler_std=clf.scaler.std)
    np.savez(directory / "weights.npz", **arrays)
    meta = {
        "format_version": FORMAT_VERSION,
        "model_type": "mlp",
        "task": task,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "layer_sizes": clf.net.layer_sizes,
        "classes": clf.classes,
        "feature_version": feature_version,
        "input_dim": clf.net.input_dim,
        "train_config": clf.config.to_dict(),
        "best_epoch": clf.history.best_epoch if clf.history else None,
        "metrics": metrics or {},
        "dataset": dataset or {},
        "numpy_version": np.__version__,
    }
    (directory / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return directory


def read_meta(directory: Path) -> dict:
    path = Path(directory) / "meta.json"
    if not path.is_file():
        raise ModelCompatibilityError(f"{directory}: falta meta.json")
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(directory: Path, expected_feature_version: str | None = None,
               expected_task: str | None = None) -> tuple[MLPClassifier, dict]:
    directory = Path(directory)
    meta = read_meta(directory)
    if meta.get("format_version") != FORMAT_VERSION or meta.get("model_type") != "mlp":
        raise ModelCompatibilityError(f"{directory.name}: formato no soportado ({meta.get('format_version')}, "
                                      f"{meta.get('model_type')})")
    fv = meta["feature_version"]
    if expected_feature_version and fv != expected_feature_version:
        raise ModelCompatibilityError(f"{directory.name}: features {fv!r}, se esperaba {expected_feature_version!r}")
    if expected_task and meta.get("task") != expected_task:
        raise ModelCompatibilityError(f"{directory.name}: tarea {meta.get('task')!r}, se esperaba {expected_task!r}")
    sizes = meta["layer_sizes"]
    if sizes[0] != feature_dim(fv) or sizes[0] != meta["input_dim"]:
        raise ModelCompatibilityError(f"{directory.name}: entrada {sizes[0]} incompatible con {fv!r}")
    if sizes[-1] != len(meta["classes"]):
        raise ModelCompatibilityError(f"{directory.name}: {sizes[-1]} salidas para {len(meta['classes'])} clases")

    with np.load(directory / "weights.npz", allow_pickle=False) as data:
        params = [data[f"p{i}"] for i in range(2 * (len(sizes) - 1))]
        scaler = Standardizer(mean=data["scaler_mean"], std=data["scaler_std"])
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        if params[2 * i].shape != (a, b) or params[2 * i + 1].shape != (b,):
            raise ModelCompatibilityError(f"{directory.name}: forma de la capa {i} no coincide con meta.json")
    if scaler.mean.shape != (sizes[0],):
        raise ModelCompatibilityError(f"{directory.name}: el estandarizador no coincide con la entrada")

    cfg = meta.get("train_config", {})
    clf = MLPClassifier(TrainConfig(**{**cfg, "hidden": tuple(cfg.get("hidden", ()))}) if cfg else None)
    clf.net = MLP(sizes, dropout=0.0)
    clf.net.params = [p.astype(np.float64) for p in params]
    clf.scaler = scaler
    clf.classes = list(meta["classes"])
    return clf, meta


def list_models(root: Path, task: str | None = None) -> list[dict]:
    """Modelos válidos bajo ``root`` (los directorios ilegibles se omiten e informan)."""
    out = []
    if not Path(root).is_dir():
        return out
    for d in sorted(Path(root).iterdir()):
        if not (d / "meta.json").is_file():
            continue
        try:
            meta = read_meta(d)
        except (OSError, ValueError) as exc:
            out.append({"name": d.name, "error": str(exc)})
            continue
        if task is None or meta.get("task") == task:
            out.append({"name": d.name, "task": meta.get("task"), "feature_version": meta.get("feature_version"),
                        "classes": meta.get("classes"), "created_at": meta.get("created_at"),
                        "metrics": meta.get("metrics", {})})
    return out
