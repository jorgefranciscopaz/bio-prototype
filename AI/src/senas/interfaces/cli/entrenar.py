"""Entrenamiento y evaluación del modelo estático.

Ejemplos::

    # Evaluar (leave-one-user-out) la red manual y la línea base RF, crudo y normalizado
    python -m senas.interfaces.cli.entrenar evaluar --modelo mlp rf --features hand-raw-v1 hand-norm-v1

    # Entrenar el modelo final con todos los usuarios y guardarlo en models/<nombre>/
    python -m senas.interfaces.cli.entrenar entrenar --nombre letras_v1
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from senas.config import get_paths
from senas.domain.features import (DEFAULT_STATIC_FEATURES, SEQ_RAW_V1, SEQUENCE_DIMS, STATIC_FEATURE_DIMS,
                                   static_features)
from senas.ml import registry
from senas.ml.datasets import duplicate_fraction, load_sequences, load_static
from senas.ml.evaluation import leave_one_group_out, stratified_kfold
from senas.ml.models import MLPClassifier, RandomForestBaseline
from senas.ml.nn.training import TrainConfig

log = logging.getLogger("entrenar")


def _dataset(args):
    paths = get_paths()
    seq = args.tipo == "secuencias"
    folder = paths.dynamic_data if seq else paths.static_data
    files = [Path(f) for f in args.datos] if args.datos else sorted(folder.glob("*.csv"))
    patron = args.patron if args.patron is not None else (None if seq else "*_2025*")
    if patron:
        files = [f for f in files if Path(f).match(patron)]
    ds = (load_sequences if seq else load_static)(files)
    log.info("Datos: %d muestras, %d usuarios, %d clases (%d archivos)",
             len(ds), len(set(ds.users)), len(ds.classes), len(files))
    return ds


def _features(args) -> list[str]:
    seq = args.tipo == "secuencias"
    fvs = args.features or [SEQ_RAW_V1 if seq else DEFAULT_STATIC_FEATURES]
    allowed = SEQUENCE_DIMS if seq else STATIC_FEATURE_DIMS
    bad = [f for f in fvs if f not in allowed]
    if bad:
        raise SystemExit(f"Features {bad} no válidas para --tipo {args.tipo}")
    return fvs


def _transform(ds, fv: str) -> np.ndarray:
    return ds.X if fv in SEQUENCE_DIMS else static_features(ds.X, fv)


def _config(args) -> TrainConfig:
    return TrainConfig(hidden=tuple(args.ocultas), dropout=args.dropout, weight_decay=args.l2, lr=args.lr,
                       batch_size=args.batch, max_epochs=args.epocas, patience=args.paciencia, seed=args.semilla)


def cmd_evaluar(args) -> int:
    ds = _dataset(args)
    report = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": ds.summary(),
              "duplicates_1e-3": duplicate_fraction(ds.X), "results": []}
    report["dataset"].pop("classes")
    for fv in _features(args):
        X = _transform(ds, fv)
        for kind in args.modelo:
            log.info("== %s | %s | leave-one-user-out", kind, fv)
            if kind == "mlp":
                factory = lambda: MLPClassifier(_config(args))  # noqa: E731
                params = _config(args).to_dict()
            else:
                factory = lambda: RandomForestBaseline(args.arboles, args.semilla)  # noqa: E731
                params = {"n_estimators": args.arboles, "seed": args.semilla}
            if len(set(ds.users.tolist())) >= 3:
                res = leave_one_group_out(factory, X, ds.y, ds.users, log=log.info)
            else:
                log.warning("Menos de 3 usuarios identificados: se usa k-fold estratificado (optimista)")
                res = stratified_kfold(factory, X, ds.y, log=log.info)
            log.info("   media=%.3f  min=%.3f  max=%.3f  macroF1=%.3f  (%.0f s)", res["mean_accuracy"],
                     res["min_accuracy"], res["max_accuracy"], res["pooled_macro_f1"], res["seconds"])
            res.pop("pooled")
            report["results"].append({"model": kind, "feature_version": fv, "params": params, **res})
    out = get_paths().reports
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"evaluacion_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Informe: %s", path)
    return 0


def cmd_entrenar(args) -> int:
    ds = _dataset(args)
    fv = _features(args)[0]
    X = _transform(ds, fv)
    clf = MLPClassifier(_config(args)).fit(X, ds.y, ds.users if len(set(ds.users.tolist())) >= 3 else None)
    h = clf.history
    metrics = {"internal_validation": ("un usuario completo retenido para la parada temprana"
                                       if len(set(ds.users.tolist())) >= 3 else "10 % estratificado aleatorio"),
               "val_accuracy": h.val_acc[h.best_epoch] if h.val_acc else None,
               "val_loss": h.val_loss[h.best_epoch] if h.val_loss else None,
               "epochs_run": len(h.train_loss), "train_seconds": round(h.seconds, 1)}
    if args.informe:
        rep = json.loads(Path(args.informe).read_text(encoding="utf-8"))
        metrics["louo"] = [{k: r[k] for k in ("model", "feature_version", "mean_accuracy", "min_accuracy",
                                              "max_accuracy", "pooled_macro_f1")} for r in rep["results"]]
    target = get_paths().models / registry.validate_model_name(args.nombre)
    registry.save_model(clf, target, fv, task="sequence" if args.tipo == "secuencias" else "static", metrics=metrics, dataset=ds.summary())
    log.info("Modelo guardado en %s (val_acc=%.3f, época %d)", target, metrics["val_accuracy"] or float("nan"),
             h.best_epoch)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("evaluar", cmd_evaluar), ("entrenar", cmd_entrenar)):
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        s.add_argument("--tipo", choices=["estatico", "secuencias"], default="estatico")
        s.add_argument("--datos", nargs="*", help="CSV del esquema (por defecto data/static/ o data/dynamic/)")
        s.add_argument("--patron", default=None,
                       help="Filtro de nombre (estático: por defecto '*_2025*', sesiones con usuario identificado)")
        s.add_argument("--features", nargs="+", choices=[*STATIC_FEATURE_DIMS, *SEQUENCE_DIMS],
                       help=f"Por defecto {DEFAULT_STATIC_FEATURES} (estático) o {SEQ_RAW_V1} (secuencias)")
        s.add_argument("--ocultas", nargs="+", type=int, default=[128, 64])
        s.add_argument("--dropout", type=float, default=0.2)
        s.add_argument("--l2", type=float, default=1e-4)
        s.add_argument("--lr", type=float, default=1e-3)
        s.add_argument("--batch", type=int, default=128)
        s.add_argument("--epocas", type=int, default=100)
        s.add_argument("--paciencia", type=int, default=10)
        s.add_argument("--semilla", type=int, default=42)
        if name == "evaluar":
            s.add_argument("--modelo", nargs="+", default=["mlp", "rf"], choices=["mlp", "rf"])
            s.add_argument("--arboles", type=int, default=150, help="Árboles de la línea base RF")
        else:
            s.add_argument("--nombre", required=True, help="Directorio de salida en models/ ([A-Za-z0-9_-])")
            s.add_argument("--informe", help="JSON de 'evaluar' para adjuntar sus métricas LOUO al modelo")
    return p


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    np.seterr(over="raise", invalid="raise")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
