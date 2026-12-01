"""Adaptador de MediaPipe: convierte sus resultados en entidades del dominio.

Es el ÚNICO módulo que conoce las estructuras de MediaPipe. Sustituye a las
seis copias de ``hand_to_vec`` y a las de ``extract_two_hands`` /
``extract_torso_pose`` repartidas en los scripts antiguos.
"""
from __future__ import annotations

import numpy as np

from senas.domain.landmarks import TORSO_POSE_IDXS, HandObservation


def landmarks_to_array(landmark_list, idxs=None) -> np.ndarray:
    """Lista de landmarks de MediaPipe -> (N, 3) float32."""
    lms = landmark_list.landmark
    if idxs is not None:
        lms = [lms[i] for i in idxs]
    return np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)


def hands_from_results(results) -> list[HandObservation]:
    """Resultado de ``mp.solutions.hands`` -> lista de manos (orden del detector)."""
    if not getattr(results, "multi_hand_landmarks", None):
        return []
    handedness = getattr(results, "multi_handedness", None) or [None] * len(results.multi_hand_landmarks)
    hands = []
    for hlm, hd in zip(results.multi_hand_landmarks, handedness):
        label = score = None
        if hd is not None and hd.classification:
            label = hd.classification[0].label
            score = float(hd.classification[0].score)
        hands.append(HandObservation(points=landmarks_to_array(hlm), handedness=label, score=score))
    return hands


def torso_from_results(results) -> np.ndarray | None:
    """Resultado de ``mp.solutions.pose`` -> (4, 3) [LS, RS, LH, RH] o None."""
    if not getattr(results, "pose_landmarks", None):
        return None
    return landmarks_to_array(results.pose_landmarks, TORSO_POSE_IDXS)


def split_by_handedness(hands: list[HandObservation]):
    """Primera mano 'Left' y primera 'Right' (o None), como hacía el recolector dinámico."""
    left = next((h for h in hands if h.handedness == "Left"), None)
    right = next((h for h in hands if h.handedness == "Right"), None)
    return left, right


class HandTracker:
    """Envoltorio de ``mp.solutions.hands.Hands`` con el preprocesado de imagen unificado.

    ``mirror=True`` aplica ``cv2.flip(frame, 1)`` antes de detectar: es lo que hicieron
    TODAS las capturas de entrenamiento, por lo que la inferencia (escritorio y API)
    debe hacer lo mismo para recibir la misma geometría (auditoría M5).
    Una instancia NO es thread-safe: cada hilo o petición necesita la suya.
    """

    def __init__(self, max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7,
                 static_image_mode=False, model_complexity=1, with_pose=False):
        import mediapipe as mp  # import diferido: el núcleo no depende de MediaPipe

        self._hands = mp.solutions.hands.Hands(
            static_image_mode=static_image_mode, max_num_hands=max_num_hands,
            model_complexity=model_complexity, min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence)
        self._pose = None
        if with_pose:
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=static_image_mode, model_complexity=model_complexity,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence)

    @staticmethod
    def prepare(frame_bgr, mirror: bool):
        import cv2

        if mirror:
            frame_bgr = cv2.flip(frame_bgr, 1)
        return frame_bgr, cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def process(self, frame_bgr, mirror: bool = True):
        """Devuelve (frame_mostrado_bgr, manos, torso|None)."""
        shown, rgb = self.prepare(frame_bgr, mirror)
        hands = hands_from_results(self._hands.process(rgb))
        torso = torso_from_results(self._pose.process(rgb)) if self._pose is not None else None
        return shown, hands, torso

    def close(self) -> None:
        self._hands.close()
        if self._pose is not None:
            self._pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
