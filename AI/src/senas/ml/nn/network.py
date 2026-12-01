"""Perceptrón multicapa: forward y backpropagation.

Arquitectura: [Dense -> ReLU -> Dropout] x (capas ocultas) -> Dense -> logits.
La salida son logits; softmax y pérdida viven en ``functional``.
"""
from __future__ import annotations

import numpy as np

from . import functional as Fn


class MLP:
    def __init__(self, layer_sizes, dropout: float = 0.0, seed: int = 0, dtype=np.float64):
        if len(layer_sizes) < 2:
            raise ValueError("Se necesitan al menos dimensión de entrada y de salida")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout debe estar en [0, 1)")
        self.layer_sizes = [int(s) for s in layer_sizes]
        self.dropout = float(dropout)
        self.rng = np.random.default_rng(seed)
        self.params: list[np.ndarray] = []  # [W0, b0, W1, b1, ...]
        for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            self.params.append(Fn.he_normal(self.rng, fan_in, fan_out, dtype))
            self.params.append(np.zeros(fan_out, dtype=dtype))
        self._cache = None

    @property
    def n_layers(self) -> int:
        return len(self.params) // 2

    @property
    def input_dim(self) -> int:
        return self.layer_sizes[0]

    @property
    def n_classes(self) -> int:
        return self.layer_sizes[-1]

    def forward(self, X: np.ndarray, training: bool = False) -> np.ndarray:
        """Devuelve logits (B, K). Con training=True guarda la caché para backward
        y aplica dropout invertido (escala 1/(1-p)), así la inferencia no reescala."""
        A = X.astype(self.params[0].dtype, copy=False)
        cache = []
        for i in range(self.n_layers):
            W, b = self.params[2 * i], self.params[2 * i + 1]
            Z = A @ W + b
            last = i == self.n_layers - 1
            mask = None
            if last:
                out = Z
            else:
                out = Fn.relu(Z)
                if training and self.dropout > 0:
                    keep = 1.0 - self.dropout
                    mask = (self.rng.random(out.shape) < keep) / keep
                    out = out * mask
            if training:
                cache.append((A, Z, mask))
            A = out
        self._cache = cache if training else None
        return A

    def backward(self, dlogits: np.ndarray) -> list[np.ndarray]:
        """dW = Aᵀ·dZ, db = Σ dZ, dA_prev = dZ·Wᵀ, dZ = dA ⊙ 1[Z>0] (⊙ máscara de dropout)."""
        if self._cache is None:
            raise RuntimeError("backward() requiere un forward(training=True) previo")
        grads = [None] * len(self.params)
        dZ = dlogits
        for i in reversed(range(self.n_layers)):
            A_prev, _, _ = self._cache[i]
            W = self.params[2 * i]
            grads[2 * i] = A_prev.T @ dZ
            grads[2 * i + 1] = dZ.sum(axis=0)
            if i > 0:
                dA = dZ @ W.T
                _, Z_prev, mask_prev = self._cache[i - 1]
                if mask_prev is not None:
                    dA = dA * mask_prev
                dZ = Fn.relu_backward(dA, Z_prev)
        return grads

    def l2_penalty(self, weight_decay: float) -> tuple[float, list[np.ndarray | None]]:
        """0.5·λ·Σ‖W‖² sobre los pesos (no sesgos) y su gradiente λ·W."""
        if weight_decay <= 0:
            return 0.0, [None] * len(self.params)
        loss = 0.0
        grads = []
        for j, p in enumerate(self.params):
            if j % 2 == 0:
                loss += 0.5 * weight_decay * float(np.sum(p * p))
                grads.append(weight_decay * p)
            else:
                grads.append(None)
        return loss, grads

    def predict_proba(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        out = [Fn.softmax(self.forward(X[i:i + batch_size])) for i in range(0, len(X), batch_size)]
        return np.vstack(out) if out else np.zeros((0, self.n_classes))
