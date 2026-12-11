"""Configuration, MediaPipe hand detector, and minimalist green renderer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Iterable
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def resource_path(relative_path: str | Path) -> Path:
    """Resolve asset paths for both source runs and PyInstaller bundles."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
    return base / relative_path


DEFAULT_MODEL_PATH = resource_path("models/hand_landmarker.task")
HAND_CONNECTIONS = (
    (0, 1), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17),
    (1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16), (17, 18), (18, 19), (19, 20),
)


@dataclass
class TrackerConfig:
    """Runtime settings for the webcam hand tracker."""

    camera_index: int = 0
    width: int = 1280
    height: int = 720
    max_num_hands: int = 2
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.6
    mirror: bool = True
    show_fps: bool = True
    show_landmark_ids: bool = False
    show_globe: bool = False
    globe_radius: int = 130
    snapshots_dir: str = "snapshots"

    def __post_init__(self) -> None:
        if self.camera_index < 0:
            raise ValueError("camera_index must be >= 0")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if not 1 <= self.max_num_hands <= 4:
            raise ValueError("max_num_hands must be between 1 and 4")
        if not (0.0 <= self.min_detection_confidence <= 1.0 and 0.0 <= self.min_tracking_confidence <= 1.0):
            raise ValueError("confidence thresholds must be between 0.0 and 1.0")
        if self.globe_radius <= 10:
            raise ValueError("globe_radius must be > 10")


@dataclass(frozen=True)
class HandLandmark:
    """Single 3D hand landmark in normalized and pixel coordinates."""

    index: int
    x: float
    y: float
    z: float
    px: int
    py: int


@dataclass(frozen=True)
class HandData:
    """Detected hand with 21 landmarks, handedness label, and confidence."""

    landmarks: tuple[HandLandmark, ...]
    handedness: str
    score: float

    @property
    def bounding_box(self) -> tuple[int, int, int, int]:
        xs, ys = [lm.px for lm in self.landmarks], [lm.py for lm in self.landmarks]
        return min(xs), min(ys), max(xs), max(ys)


class HandDetector:
    """MediaPipe HandLandmarker wrapper for real-time 21-point tracking."""

    def __init__(self, config: TrackerConfig, model_path: Path = DEFAULT_MODEL_PATH, landmarker: object | None = None) -> None:
        self.config = config
        self._last_ts = -1
        if landmarker is not None:
            self._landmarker = landmarker
        else:
            if not model_path.exists():
                model_path.parent.mkdir(parents=True, exist_ok=True)
                urlretrieve(MODEL_URL, model_path)
            opts = vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=config.max_num_hands,
                min_hand_detection_confidence=config.min_detection_confidence,
                min_hand_presence_confidence=config.min_detection_confidence,
                min_tracking_confidence=config.min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(opts)

    def process(self, bgr_frame: np.ndarray, timestamp_ms: int, mirrored: bool = False) -> list[HandData]:
        """Detect hands on a BGR frame and return normalized HandData objects."""
        if bgr_frame is None or bgr_frame.size == 0:
            return []
        self._last_ts = max(timestamp_ms, self._last_ts + 1)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
        res = self._landmarker.detect_for_video(mp_img, self._last_ts)
        h, w = bgr_frame.shape[:2]
        raw_hands: Iterable = getattr(res, "hand_landmarks", None) or []
        raw_handed: Iterable = getattr(res, "handedness", None) or []
        hands: list[HandData] = []
        for idx, raw_lms in enumerate(raw_hands):
            lms = tuple(
                HandLandmark(
                    i, float(lm.x), float(lm.y), float(lm.z),
                    max(0, min(w - 1, int(round(float(lm.x) * w)))) if w > 0 else 0,
                    max(0, min(h - 1, int(round(float(lm.y) * h)))) if h > 0 else 0,
                )
                for i, lm in enumerate(raw_lms)
            )
            label, score = "Unknown", 0.0
            if idx < len(raw_handed) and raw_handed[idx]:
                cat = raw_handed[idx][0]
                label = getattr(cat, "category_name", None) or getattr(cat, "display_name", "Unknown")
                if mirrored and label in ("Left", "Right"):
                    label = "Right" if label == "Left" else "Left"
                score = float(getattr(cat, "score", 0.0))
            hands.append(HandData(landmarks=lms, handedness=label, score=score))
        return hands

    def close(self) -> None:
        if self._landmarker is not None and hasattr(self._landmarker, "close"):
            self._landmarker.close()


class HandRenderer:
    """Minimalist precision-green 21-point skeleton and HUD renderer."""

    def __init__(self, config: TrackerConfig) -> None:
        self.config = config

    def draw(
        self, frame: np.ndarray, hands: list[HandData], fps: float = 0.0,
        show_landmark_ids: bool | None = None, mirror: bool | None = None,
        globe_visible: bool = False, pinch_point: tuple[int, int] | None = None,
        portal_seconds: float | None = None,
    ) -> np.ndarray:
        out = frame.copy()
        show_ids = self.config.show_landmark_ids if show_landmark_ids is None else show_landmark_ids
        is_mirrored = self.config.mirror if mirror is None else mirror

        for hand in hands:
            pts = {lm.index: (lm.px, lm.py) for lm in hand.landmarks}
            for a, b in HAND_CONNECTIONS:
                if a in pts and b in pts:
                    cv2.line(out, pts[a], pts[b], (90, 210, 60), 1, cv2.LINE_AA)
            for lm in hand.landmarks:
                cv2.circle(out, (lm.px, lm.py), 3, (120, 240, 100), -1, cv2.LINE_AA)
                if show_ids:
                    cv2.putText(out, str(lm.index), (lm.px + 5, lm.py - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 240, 180), 1, cv2.LINE_AA)
            if hand.landmarks:
                x_min, y_min, _, _ = hand.bounding_box
                cv2.putText(out, f"{hand.handedness} ({hand.score:.2f})", (max(8, x_min - 10), max(20, y_min - 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 240, 180), 1, cv2.LINE_AA)

        if pinch_point is not None:
            cv2.circle(out, pinch_point, 12, (120, 255, 120), 2, cv2.LINE_AA)
            cv2.putText(out, "PINCH LOCKED", (pinch_point[0] + 16, pinch_point[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 255, 140), 1, cv2.LINE_AA)

        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (min(out.shape[1], 720), 56), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, out, 0.35, 0, out)
        parts = ([f"FPS: {fps:.1f}"] if self.config.show_fps else []) + [
            f"Hands: {len(hands)}/{self.config.max_num_hands}",
            f"Mirror: {'ON' if is_mirrored else 'OFF'}",
            f"IDs: {'ON' if show_ids else 'OFF'}",
            f"Globe: {'ON' if globe_visible else 'OFF'}",
        ] + ([f"Portal: {portal_seconds:.1f}/1.0s"] if portal_seconds is not None else [])
        cv2.putText(out, " | ".join(parts), (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(out, "Q/Esc: Quit  M: Mirror  L: IDs  G: Globe  S: Snapshot", (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 210, 255), 1, cv2.LINE_AA)
        return out
