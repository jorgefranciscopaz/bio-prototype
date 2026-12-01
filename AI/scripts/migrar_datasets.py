"""Migra los CSV estáticos heredados al esquema único (``data/static/``).

No modifica ni borra los originales. Escribe un informe JSON con las filas
rechazadas por motivo.

Uso (desde cualquier directorio)::

    python AI/scripts/migrar_datasets.py                 # sesiones personalizadas + numeros
    python AI/scripts/migrar_datasets.py --incluir-estaticos   # + data/estaticos (620 MB)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from senas.config import get_paths  # noqa: E402
from senas.domain.errors import DatasetError  # noqa: E402
from senas.ml.datasets import SEQUENCE_COLUMNS, STATIC_COLUMNS, fingerprint  # noqa: E402
from senas.ml.migration import (MigrationReport, migrate_flat_dir, migrate_sequence_dir,  # noqa: E402
                                 migrate_session_dir)

log = logging.getLogger("migrar")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--incluir-estaticos", action="store_true",
                   help="Migrar también data/estaticos (520 k filas de un único usuario sin identificar)")
    p.add_argument("--sobrescribir", action="store_true", help="Reemplazar archivos ya migrados")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    paths = get_paths()
    out_dir = paths.static_data
    quarantine = out_dir / "_cuarentena"
    out_dir.mkdir(parents=True, exist_ok=True)
    reports, written = [], []

    def write(df, name, report):
        target = out_dir / f"{name}.csv"
        if target.exists() and not args.sobrescribir:
            log.info("Ya existe %s (usa --sobrescribir)", target.name)
            return
        assert list(df.columns) == STATIC_COLUMNS
        df.to_csv(target, index=False, float_format="%.7g")
        written.append(target)
        log.info("%-32s %6d filas  rechazadas=%s", target.name, report.rows_out, report.rejected or "-")

    legacy_sessions = paths.legacy_data / "entrenamiento_personalizado"
    for session_dir in sorted(d for d in legacy_sessions.iterdir() if d.is_dir()):
        report = MigrationReport(source=str(session_dir.relative_to(paths.legacy_data)))
        try:
            df = migrate_session_dir(session_dir, report)
        except DatasetError as exc:
            log.warning("Cuarentena: %s", exc)
            quarantine.mkdir(parents=True, exist_ok=True)
            (quarantine / f"{session_dir.name}.txt").write_text(
                f"Origen: {session_dir}\nMotivo: {exc}\nEl original se conserva sin cambios.\n", encoding="utf-8")
            report.rejected["sesión en cuarentena"] = -1
            reports.append(asdict(report))
            continue
        write(df, session_dir.name, report)
        reports.append(asdict(report))

    flat = [("numeros", "desconocido_numeros")]
    if args.incluir_estaticos:
        flat.append(("estaticos", "desconocido_estaticos"))
    for folder, user in flat:
        src = paths.legacy_data / folder
        if not src.exists():
            continue
        report = MigrationReport(source=folder)
        write(migrate_flat_dir(src, user, report), f"{user}_{folder}", report)
        reports.append(asdict(report))

    # Secuencias dinámicas -> data/dynamic/
    seq_dir = paths.dynamic_data
    seq_dir.mkdir(parents=True, exist_ok=True)
    for folder in ("dias", "dinamicos", "meses"):
        src = paths.legacy_data / folder
        if not src.exists():
            continue
        report = MigrationReport(source=folder)
        target = seq_dir / f"desconocido_{folder}.csv"
        try:
            df = migrate_sequence_dir(src, "desconocido", report)
        except DatasetError as exc:
            log.warning("Cuarentena: %s", exc)
            (seq_dir / "_cuarentena").mkdir(exist_ok=True)
            (seq_dir / "_cuarentena" / f"{folder}.txt").write_text(
                f"Origen: {src}\nMotivo: {exc}\nEl original se conserva sin cambios.\n", encoding="utf-8")
            report.rejected["carpeta en cuarentena"] = -1
            reports.append(asdict(report))
            continue
        if target.exists() and not args.sobrescribir:
            log.info("Ya existe %s (usa --sobrescribir)", target.name)
        else:
            assert list(df.columns) == SEQUENCE_COLUMNS
            df.to_csv(target, index=False, float_format="%.7g")
            written.append(target)
            log.info("%-32s %6d secuencias  rechazadas=%s", target.name, report.rows_out, report.rejected or "-")
        reports.append(asdict(report))

    summary = {"archivos": [p.name for p in written], "fingerprint": fingerprint(written) if written else None,
               "fuentes": reports}
    (out_dir / "migracion.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Informe: %s", out_dir / "migracion.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
