"""Síntesis de voz (pyttsx3) en un hilo dedicado con cola, cierre controlado."""
from __future__ import annotations

import logging
import queue
import threading

log = logging.getLogger(__name__)


class Speaker:
    def __init__(self, rate: int = 175, volume: float = 1.0):
        import pyttsx3

        self._rate, self._volume = rate, max(0.0, min(1.0, volume))
        self._pyttsx3 = pyttsx3
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="tts", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        engine = self._pyttsx3.init()  # el motor se crea en el hilo que lo usa
        engine.setProperty("rate", self._rate)
        engine.setProperty("volume", self._volume)
        while True:
            text = self._q.get()
            if text is None:
                return
            try:
                engine.say(text)
                engine.runAndWait()
            except RuntimeError:
                log.exception("Error de síntesis de voz")

    def say(self, text: str) -> None:
        self._q.put(text)

    def close(self, timeout: float = 5.0) -> None:
        self._q.put(None)
        self._thread.join(timeout)
