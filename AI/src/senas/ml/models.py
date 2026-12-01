"""Clasificadores con interfaz común ``fit / predict_proba / classes``.

- ``MLPClassifier``: red manual NumPy (modelo de producción). Ajusta el
  estandarizador SOLO con entrenamiento (corrige la fuga M1) y separa la
  validación de la parada temprana POR GRUPO (usuario) cuando se le pasan grupos.
- ``RandomForestBaseline``: línea base experimental (scikit-learn, import diferido).
  No se persiste: solo sirve para comparar en el mismo protocolo.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .nn.network import MLP
from .nn.training import History, TrainConfig, train


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Standardizer":
        std = X.std(axis=0)
        return cls(mean=X.mean(axis=0), std=np.where(std < 1e-8, 1.0, std))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


def _validation_split(y, groups, rng, fraction=0.1):
    """Máscara de validación: un grupo completo si hay >= 3 grupos; si no, 10 % estratificado."""
    if groups is not None and len(set(groups.tolist())) >= 3:
        uniq = np.array(sorted(set(groups.tolist())))
        return groups == rng.choice(uniq)
    mask = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        n = max(1, int(round(len(idx) * fraction))) if len(idx) > 1 else 0
        mask[rng.choice(idx, n, replace=False)] = True
    return mask


class MLPClassifier:
    kind = "mlp"

    def __init__(self, config: TrainConfig | None = None):
        self.config = config or TrainConfig()
        self.net: MLP | None = None
        self.scaler: Standardizer | None = None
        self.classes: list[str] = []
        self.history: History | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> "MLPClassifier":
        self.classes = sorted(set(np.asarray(y).tolist()))
        yi = np.searchsorted(self.classes, y)
        val = _validation_split(yi, groups, np.random.default_rng(self.config.seed))
        self.scaler = Standardizer.fit(X[~val])
        Xs = self.scaler.transform(X)
        self.net, self.history = train(Xs[~val], yi[~val], len(self.classes), self.config, Xs[val], yi[val])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Modelo no entrenado")
        return self.net.predict_proba(self.scaler.transform(np.asarray(X, dtype=np.float64)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.classes)[self.predict_proba(X).argmax(axis=1)]


class RandomForestBaseline:
    kind = "rf"

    def __init__(self, n_estimators: int = 150, seed: int = 42):
        self.n_estimators, self.seed = n_estimators, seed
        self.model = None
        self.classes: list[str] = []

    def fit(self, X, y, groups=None) -> "RandomForestBaseline":
        from sklearn.ensemble import RandomForestClassifier

        self.model = RandomForestClassifier(self.n_estimators, n_jobs=-1, random_state=self.seed).fit(X, y)
        self.classes = [str(c) for c in self.model.classes_]
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def predict(self, X):
        return self.model.predict(X)
