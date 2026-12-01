"""Cámara OpenCV con apertura y lectura uniformes (sustituye las 7 inicializaciones copiadas)."""
from __future__ import annotations

import logging
import time

from senas.config import CameraConfig
from senas.domain.errors import SenasError

log = logging.getLogger(__name__)


class CameraError(SenasError):
    pass


class Camera:
    def __init__(self, config: CameraConfig = CameraConfig(), max_consecutive_failures: int = 60):
        import cv2

        self.config = config
        self.max_failures = max_consecutive_failures
        self._cap = (cv2.VideoCapture(config.index, cv2.CAP_DSHOW) if config.use_dshow
                     else cv2.VideoCapture(config.index))
        if not self._cap.isOpened():
            raise CameraError(f"No se pudo abrir la cámara {config.index}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)

    def frames(self):
        """Genera frames BGR. Ante fallos de lectura espera 50 ms (sin bucle activo, F8) y,
        tras ``max_consecutive_failures`` seguidos, lanza CameraError en vez de girar en vacío."""
        failures = 0
        while True:
            ok, frame = self._cap.read()
            if not ok:
                failures += 1
                if failures >= self.max_failures:
                    raise CameraError(f"La cámara dejó de entregar imágenes ({failures} fallos seguidos)")
                time.sleep(0.05)
                continue
            failures = 0
            yield frame

    def close(self) -> None:
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
