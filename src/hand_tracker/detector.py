"""MediaPipe HandLandmarker wrapper for real-time 21-point hand tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

from .config import TrackerConfig

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("models") / "hand_landmarker.task"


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
        """Return (x_min, y_min, x_max, y_max) in pixel coordinates."""
        xs = [lm.px for lm in self.landmarks]
        ys = [lm.py for lm in self.landmarks]
        return min(xs), min(ys), max(xs), max(ys)


def ensure_model_file(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Ensure the MediaPipe hand_landmarker.task model exists locally."""
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(MODEL_URL, model_path)
    return model_path


def _clamp_pixel(value: float, limit: int) -> int:
    if limit <= 0:
        return 0
    return max(0, min(limit - 1, int(round(value * limit))))


def _normalize_handedness(label: str, mirrored: bool) -> str:
    """Flip Left/Right when the input frame was horizontally mirrored."""
    if not mirrored:
        return label
    if label == "Left":
        return "Right"
    if label == "Right":
        return "Left"
    return label


class HandDetector:
    """Detects up to ``max_num_hands`` hands and their 21 landmarks per frame."""

    def __init__(
        self,
        config: TrackerConfig,
        model_path: Path = DEFAULT_MODEL_PATH,
        landmarker: object | None = None,
    ) -> None:
        self.config = config
        self._last_timestamp_ms = -1

        if landmarker is not None:
            self._landmarker = landmarker
        else:
            resolved_model = ensure_model_file(model_path)
            options = vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(resolved_model)
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=config.max_num_hands,
                min_hand_detection_confidence=config.min_detection_confidence,
                min_hand_presence_confidence=config.min_detection_confidence,
                min_tracking_confidence=config.min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)

    def process(
        self,
        bgr_frame: np.ndarray,
        timestamp_ms: int,
        mirrored: bool = False,
    ) -> list[HandData]:
        """Run hand landmark detection on a BGR frame and return structured hands."""
        if bgr_frame is None or bgr_frame.size == 0:
            return []

        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        height, width = bgr_frame.shape[:2]
        return self._extract_hands(result, width=width, height=height, mirrored=mirrored)

    @staticmethod
    def _extract_hands(
        result: object,
        width: int,
        height: int,
        mirrored: bool = False,
    ) -> list[HandData]:
        raw_hands: Iterable = getattr(result, "hand_landmarks", None) or []
        raw_handedness: Iterable = getattr(result, "handedness", None) or []

        hands: list[HandData] = []
        for idx, raw_landmarks in enumerate(raw_hands):
            landmarks = tuple(
                HandLandmark(
                    index=lm_idx,
                    x=float(lm.x),
                    y=float(lm.y),
                    z=float(lm.z),
                    px=_clamp_pixel(float(lm.x), width),
                    py=_clamp_pixel(float(lm.y), height),
                )
                for lm_idx, lm in enumerate(raw_landmarks)
            )

            label = "Unknown"
            score = 0.0
            if idx < len(raw_handedness) and raw_handedness[idx]:
                category = raw_handedness[idx][0]
                raw_label = getattr(category, "category_name", None) or getattr(
                    category, "display_name", "Unknown"
                )
                label = _normalize_handedness(raw_label, mirrored=mirrored)
                score = float(getattr(category, "score", 0.0))

            hands.append(
                HandData(
                    landmarks=landmarks,
                    handedness=label,
                    score=score,
                )
            )
        return hands

    def close(self) -> None:
        """Release MediaPipe landmarker resources."""
        if self._landmarker is not None and hasattr(self._landmarker, "close"):
            self._landmarker.close()

    def __enter__(self) -> HandDetector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
