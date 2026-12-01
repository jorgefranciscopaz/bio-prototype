"""Configuración centralizada: rutas absolutas y variables de entorno.

Todas las rutas se resuelven desde la ubicación de este archivo, nunca desde el
directorio de trabajo, para que cualquier script funcione igual se ejecute desde
donde se ejecute. Cada ruta se puede sobrescribir con una variable de entorno.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

AI_DIR = Path(__file__).resolve().parents[2]  # .../AI
REPO_ROOT = AI_DIR.parent


def _env_path(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser().resolve() if value else default


@dataclass(frozen=True)
class Paths:
    data: Path
    legacy_data: Path
    models: Path
    legacy_models: Path
    reports: Path
    secrets: Path

    @property
    def static_data(self) -> Path:
        return self.data / "static"

    @property
    def dynamic_data(self) -> Path:
        return self.data / "dynamic"

    @property
    def glove_data(self) -> Path:
        return self.data / "glove"

    @property
    def firebase_config(self) -> Path:
        return _env_path("SENAS_FIREBASE_CONFIG", self.secrets / "firebase_config.json")


def get_paths() -> Paths:
    return Paths(
        data=_env_path("SENAS_DATA_DIR", AI_DIR / "data"),
        legacy_data=AI_DIR / "data",
        models=_env_path("SENAS_MODELS_DIR", AI_DIR / "models"),
        legacy_models=AI_DIR / "modelos",
        reports=_env_path("SENAS_REPORTS_DIR", AI_DIR / "reports"),
        secrets=_env_path("SENAS_SECRETS_DIR", REPO_ROOT / "secrets"),
    )


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    width: int = 640
    height: int = 480
    use_dshow: bool = False
    mirror: bool = True  # la captura histórica siempre espejó (cv2.flip(frame, 1))


@dataclass(frozen=True)
class ApiConfig:
    host: str = os.environ.get("SENAS_API_HOST", "127.0.0.1")
    port: int = int(os.environ.get("SENAS_API_PORT", "5000"))
    cors_origins: tuple[str, ...] = tuple(
        o.strip() for o in os.environ.get(
            "SENAS_CORS_ORIGINS", "http://localhost:8080,http://localhost:5173").split(",") if o.strip()
    )
    max_image_bytes: int = 2 * 1024 * 1024
