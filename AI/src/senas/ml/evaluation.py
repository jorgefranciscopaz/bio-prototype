"""Métricas y protocolos de evaluación (validación por usuario, sin fugas)."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np


def confusion_matrix(y_true, y_pred, classes) -> np.ndarray:
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    return cm


def classification_metrics(y_true, y_pred, classes) -> dict:
    cm = confusion_matrix(y_true, y_pred, classes)
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    pred = cm.sum(axis=0)
    precision = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    present = support > 0
    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_class": {c: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
                      for c, p, r, f, s in zip(classes, precision, recall, f1, support)},
        "confusion_matrix": cm.tolist(),
    }


def leave_one_group_out(model_factory: Callable, X, y, groups, log: Callable | None = None) -> dict:
    """Entrena con todos los grupos menos uno y evalúa en el excluido, para cada grupo.

    El estandarizado y cualquier ajuste ocurren dentro de ``fit`` (solo con train).
    """
    classes = sorted(set(np.asarray(y).tolist()))
    per_group, all_true, all_pred = {}, [], []
    t0 = time.perf_counter()
    for g in sorted(set(np.asarray(groups).tolist())):
        test = groups == g
        model = model_factory().fit(X[~test], y[~test], groups[~test])
        pred = np.asarray(model.predict(X[test])).astype(str)
        per_group[g] = float(np.mean(pred == y[test]))
        all_true.append(y[test]); all_pred.append(pred)
        if log:
            log(f"  {g:<32} acc={per_group[g]:.3f}")
    accs = np.array(list(per_group.values()))
    pooled = classification_metrics(np.concatenate(all_true), np.concatenate(all_pred), classes)
    return {
        "protocol": "leave-one-user-out",
        "mean_accuracy": float(accs.mean()),
        "std_accuracy": float(accs.std()),
        "min_accuracy": float(accs.min()),
        "max_accuracy": float(accs.max()),
        "worst_group": min(per_group, key=per_group.get),
        "per_group": per_group,
        "pooled_macro_f1": pooled["macro_f1"],
        "pooled": pooled,
        "seconds": time.perf_counter() - t0,
    }
