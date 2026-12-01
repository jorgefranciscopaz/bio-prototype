"""Bucle de entrenamiento: mini-batches, regularización L2, validación y parada temprana."""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from . import functional as Fn
from .network import MLP
from .optimizers import make_optimizer

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    hidden: tuple[int, ...] = (128, 64)
    dropout: float = 0.2
    weight_decay: float = 1e-4
    optimizer: str = "adam"
    lr: float = 1e-3
    batch_size: int = 128
    max_epochs: int = 100
    patience: int = 10
    seed: int = 42

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        return d


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    best_epoch: int = -1
    seconds: float = 0.0


def evaluate_loss(model: MLP, X: np.ndarray, y: np.ndarray, batch_size: int = 8192) -> tuple[float, float]:
    total, correct = 0.0, 0
    for i in range(0, len(X), batch_size):
        logits = model.forward(X[i:i + batch_size])
        loss, _ = Fn.cross_entropy(logits, y[i:i + batch_size])
        total += loss * len(logits)
        correct += int((logits.argmax(axis=1) == y[i:i + batch_size]).sum())
    return total / len(X), correct / len(X)


def train(X: np.ndarray, y: np.ndarray, n_classes: int, config: TrainConfig,
          X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> tuple[MLP, History]:
    """Entrena un MLP. ``y`` son índices de clase. Si hay validación, aplica parada
    temprana sobre su pérdida y restaura los mejores pesos."""
    model = MLP([X.shape[1], *config.hidden, n_classes], dropout=config.dropout, seed=config.seed)
    opt = make_optimizer(config.optimizer, model.params, config.lr)
    rng = np.random.default_rng(config.seed)
    hist = History()
    best_loss, best_params, waited = np.inf, None, 0
    t0 = time.perf_counter()

    for epoch in range(config.max_epochs):
        order = rng.permutation(len(X))
        for i in range(0, len(X), config.batch_size):
            idx = order[i:i + config.batch_size]
            logits = model.forward(X[idx], training=True)
            _, dlogits = Fn.cross_entropy(logits, y[idx])
            grads = model.backward(dlogits)
            _, l2g = model.l2_penalty(config.weight_decay)
            grads = [g if r is None else g + r for g, r in zip(grads, l2g)]
            opt.step(grads)

        tl, ta = evaluate_loss(model, X, y)
        hist.train_loss.append(tl)
        hist.train_acc.append(ta)
        if X_val is None:
            continue
        vl, va = evaluate_loss(model, X_val, y_val)
        hist.val_loss.append(vl)
        hist.val_acc.append(va)
        log.debug("época %d  train %.4f/%.3f  val %.4f/%.3f", epoch, tl, ta, vl, va)
        if vl < best_loss - 1e-6:
            best_loss, waited, hist.best_epoch = vl, 0, epoch
            best_params = [p.copy() for p in model.params]
        else:
            waited += 1
            if waited >= config.patience:
                break

    if best_params is not None:
        for p, b in zip(model.params, best_params):
            p[...] = b
    else:
        hist.best_epoch = len(hist.train_loss) - 1
    hist.seconds = time.perf_counter() - t0
    return model, hist
