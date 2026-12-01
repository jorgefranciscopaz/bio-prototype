"""Funciones matemáticas puras: inicialización, activaciones y pérdida."""
from __future__ import annotations

import numpy as np


def he_normal(rng: np.random.Generator, fan_in: int, fan_out: int, dtype=np.float64) -> np.ndarray:
    """W ~ N(0, 2/fan_in): conserva la varianza de las activaciones con ReLU."""
    return (rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)).astype(dtype)


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0)


def relu_backward(dA: np.ndarray, z: np.ndarray) -> np.ndarray:
    return dA * (z > 0)


def log_softmax(z: np.ndarray) -> np.ndarray:
    """Estable: z - max(z) - log(sum(exp(z - max)))."""
    shifted = z - z.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def softmax(z: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(z))


def cross_entropy(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Entropía cruzada media y su gradiente respecto a los logits.

    y: índices de clase (B,). Gradiente combinado softmax+CE: (p - onehot) / B.
    """
    B = logits.shape[0]
    logp = log_softmax(logits)
    loss = -float(logp[np.arange(B), y].mean())
    grad = np.exp(logp)
    grad[np.arange(B), y] -= 1.0
    return loss, grad / B
