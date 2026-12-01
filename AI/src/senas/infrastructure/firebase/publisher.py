"""Adaptador de Firebase Realtime Database.

El resto del sistema solo conoce ``PhrasePublisher.publish(texto)``; el SDK
(firebase_admin) queda encapsulado aquí. Las escrituras ocurren en un hilo para
no bloquear la cámara, y ``close()`` vacía la cola y espera al hilo, así que la
última frase enviada antes de salir no se pierde (auditoría F9).
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from senas.config import REPO_ROOT
from senas.domain.errors import SenasError

log = logging.getLogger(__name__)


class FirebaseConfigError(SenasError):
    pass


@dataclass(frozen=True)
class FirebaseConfig:
    service_account: Path
    database_url: str
    live_path: str
    last_path: str
    history_path: str

    # Claves aceptadas en secrets/firebase_config.json -> "paths". El archivo real usa
    # oracionActual/ultimaEnviada/historial; el script antiguo buscaba live/last/history,
    # por lo que nunca aplicaba las rutas configuradas. Se aceptan ambos nombres de forma explícita.
    _ALIASES = {"live": ("oracionActual", "live"), "last": ("ultimaEnviada", "last"),
                "history": ("historial", "history")}

    @classmethod
    def load(cls, path: Path) -> "FirebaseConfig":
        path = Path(path)
        if not path.is_file():
            raise FirebaseConfigError(f"No existe la configuración de Firebase: {path}")
        cfg = json.loads(path.read_text(encoding="utf-8"))
        paths = cfg.get("paths") or {}
        unknown = set(paths) - {a for names in cls._ALIASES.values() for a in names}
        if unknown:
            raise FirebaseConfigError(f"Claves desconocidas en 'paths': {sorted(unknown)}")
        resolved = {}
        for key, names in cls._ALIASES.items():
            value = next((paths[n] for n in names if paths.get(n)), None)
            if not value:
                raise FirebaseConfigError(f"Falta la ruta '{names[0]}' en 'paths'")
            resolved[key] = value
        sa = cfg.get("serviceAccountPath")
        url = cfg.get("databaseURL")
        if not sa or not url:
            raise FirebaseConfigError("Faltan 'serviceAccountPath' o 'databaseURL'")
        sa_path = Path(sa) if Path(sa).is_absolute() else REPO_ROOT / sa
        return cls(sa_path, url, resolved["live"], resolved["last"], resolved["history"])


class RealtimeDatabase(Protocol):
    def set(self, path: str, value) -> None: ...
    def push(self, path: str, value) -> None: ...


class FirebaseAdminDatabase:
    """Implementación real con firebase_admin."""

    def __init__(self, config: FirebaseConfig):
        import firebase_admin
        from firebase_admin import credentials, db

        if not config.service_account.is_file():
            raise FirebaseConfigError(f"No existe la credencial: {config.service_account}")
        if not firebase_admin._apps:
            firebase_admin.initialize_app(credentials.Certificate(str(config.service_account)),
                                          {"databaseURL": config.database_url})
        self._db = db

    def set(self, path, value):
        self._db.reference(path).set(value)

    def push(self, path, value):
        self._db.reference(path).push(value)


class PhrasePublisher:
    """Publica frases finales: oración actual, última enviada e historial (comportamiento original)."""

    def __init__(self, database: RealtimeDatabase, config: FirebaseConfig, retries: int = 2):
        self._db, self._cfg, self._retries = database, config, retries
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="firebase", daemon=True)
        self.failed = 0
        self._thread.start()

    def publish(self, text: str) -> dict:
        payload = {"texto": text, "ts": int(time.time() * 1000)}
        self._q.put(payload)
        return payload

    def _send(self, payload: dict) -> None:
        self._db.set(self._cfg.live_path, payload["texto"])
        self._db.set(self._cfg.last_path, payload)
        self._db.push(self._cfg.history_path, payload)

    def _run(self) -> None:
        while True:
            payload = self._q.get()
            if payload is None:
                self._q.task_done()
                return
            for attempt in range(self._retries + 1):
                try:
                    self._send(payload)
                    log.info("Frase enviada a Firebase: %s", payload["texto"])
                    break
                except Exception:  # errores de red/SDK: se registran con traza y se reintenta
                    log.exception("Fallo al enviar a Firebase (intento %d)", attempt + 1)
                    time.sleep(0.5 * (attempt + 1))
            else:
                self.failed += 1
            self._q.task_done()

    def close(self, timeout: float = 10.0) -> None:
        self._q.put(None)
        self._thread.join(timeout)
        if self._thread.is_alive():
            log.error("El envío a Firebase no terminó en %.0f s; pueden quedar frases sin enviar", timeout)
