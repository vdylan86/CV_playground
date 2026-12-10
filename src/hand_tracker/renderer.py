"""OpenCV skeleton, label, and HUD renderer for detected hands."""

from __future__ import annotations

import cv2
import numpy as np

from .config import TrackerConfig
from .detector import HandData

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17),  # Palm
    (1, 2), (2, 3), (3, 4),  # Thumb
    (5, 6), (6, 7), (7, 8),  # Index
    (9, 10), (10, 11), (11, 12),  # Middle
    (13, 14), (14, 15), (15, 16),  # Ring
    (17, 18), (18, 19), (19, 20),  # Pinky
)

# Minimalist Precision Green palette (BGR)
LINE_COLOR: tuple[int, int, int] = (90, 210, 60)
DOT_COLOR: tuple[int, int, int] = (120, 240, 100)
LABEL_COLOR: tuple[int, int, int] = (180, 240, 180)


class HandRenderer:
    """Draws a minimalist precision-green 21-point hand skeleton and HUD."""

    def __init__(self, config: TrackerConfig) -> None:
        self.config = config

    def draw(
        self,
        frame: np.ndarray,
        hands: list[HandData],
        fps: float = 0.0,
        show_landmark_ids: bool | None = None,
        mirror: bool | None = None,
        globe_visible: bool = False,
        pinch_point: tuple[int, int] | None = None,
        portal_seconds: float | None = None,
    ) -> np.ndarray:
        """Render hand skeletons, pinch indicator, and HUD onto a copy of ``frame``."""
        output = frame.copy()
        show_ids = (
            self.config.show_landmark_ids
            if show_landmark_ids is None
            else show_landmark_ids
        )
        is_mirrored = self.config.mirror if mirror is None else mirror

        for hand in hands:
            self._draw_hand(output, hand, show_ids=show_ids)

        if pinch_point is not None:
            cv2.circle(output, pinch_point, 12, (120, 255, 120), 2, cv2.LINE_AA)
            cv2.putText(
                output,
                "PINCH LOCKED",
                (pinch_point[0] + 16, pinch_point[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (140, 255, 140),
                1,
                cv2.LINE_AA,
            )

        self._draw_hud(
            output,
            hand_count=len(hands),
            fps=fps,
            is_mirrored=is_mirrored,
            show_ids=show_ids,
            globe_visible=globe_visible,
            portal_seconds=portal_seconds,
        )
        return output

    def _draw_hand(
        self,
        frame: np.ndarray,
        hand: HandData,
        show_ids: bool,
    ) -> None:
        points = {lm.index: (lm.px, lm.py) for lm in hand.landmarks}

        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx in points and end_idx in points:
                cv2.line(
                    frame,
                    points[start_idx],
                    points[end_idx],
                    LINE_COLOR,
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )

        for lm in hand.landmarks:
            cv2.circle(frame, (lm.px, lm.py), 3, DOT_COLOR, -1, cv2.LINE_AA)
            if show_ids:
                cv2.putText(
                    frame,
                    str(lm.index),
                    (lm.px + 5, lm.py - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    LABEL_COLOR,
                    1,
                    cv2.LINE_AA,
                )

        if hand.landmarks:
            x_min, y_min, _, _ = hand.bounding_box
            label = f"{hand.handedness} ({hand.score:.2f})"
            text_x = max(8, x_min - 10)
            text_y = max(20, y_min - 18)
            cv2.putText(
                frame,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                LABEL_COLOR,
                1,
                cv2.LINE_AA,
            )

    def _draw_hud(
        self,
        frame: np.ndarray,
        hand_count: int,
        fps: float,
        is_mirrored: bool,
        show_ids: bool,
        globe_visible: bool,
        portal_seconds: float | None = None,
    ) -> None:
        h, w = frame.shape[:2]
        bar_height = 56
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (min(w, 720), bar_height), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        status_parts = [f"Hands: {hand_count}/{self.config.max_num_hands}"]
        if self.config.show_fps:
            status_parts.insert(0, f"FPS: {fps:.1f}")
        status_parts.append(f"Mirror: {'ON' if is_mirrored else 'OFF'}")
        status_parts.append(f"IDs: {'ON' if show_ids else 'OFF'}")
        status_parts.append(f"Globe: {'ON' if globe_visible else 'OFF'}")
        if portal_seconds is not None:
            status_parts.append(f"Portal: {portal_seconds:.1f}/1.0s")

        cv2.putText(
            frame,
            " | ".join(status_parts),
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Q/Esc: Quit  M: Mirror  L: IDs  G: Globe  S: Snapshot",
            (12, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 210, 255),
            1,
            cv2.LINE_AA,
        )
