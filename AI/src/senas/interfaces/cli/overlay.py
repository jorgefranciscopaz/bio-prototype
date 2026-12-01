"""Dibujo sobre el frame (solo presentación, sin lógica)."""
from __future__ import annotations

import cv2

GREEN, ORANGE, YELLOW, WHITE, RED = (0, 255, 0), (0, 165, 255), (0, 255, 255), (255, 255, 255), (0, 0, 255)
_BUTTON_COLORS = {"ENVIAR": (40, 140, 40), "BACKSPACE": (40, 40, 180), "ESPACIO": (180, 120, 40)}


def text(frame, msg, y, color=WHITE, scale=0.9, x=30):
    cv2.putText(frame, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def buttons(frame, layout, hovered=None, progress=0.0):
    for name, (x1, y1, x2, y2) in layout.items():
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255) if name == hovered else _BUTTON_COLORS[name], -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), WHITE, 2)
        if name == hovered:
            cv2.rectangle(frame, (x1, y2 - 8), (x1 + int((x2 - x1) * progress), y2), GREEN, -1)
        (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        cv2.putText(frame, name, (x1 + (x2 - x1 - tw) // 2, y1 + (y2 - y1 + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2, cv2.LINE_AA)


def fingertip(frame, px, py):
    cv2.circle(frame, (px, py), 9, YELLOW, -1)
    cv2.circle(frame, (px, py), 14, (0, 0, 0), 2)


def progress_bar(frame, fraction, y=110, x=40, width=540):
    cv2.rectangle(frame, (x, y), (x + int(width * max(0.0, min(1.0, fraction))), y + 20), GREEN, -1)


def draw_landmarks(frame, hands):
    h, w = frame.shape[:2]
    for hand in hands:
        for x, y, _ in hand.points:
            cv2.circle(frame, (int(x * w), int(y * h)), 3, GREEN, -1)
