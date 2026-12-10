"""Unit tests for HandDetector with mocked MediaPipe results."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_tracker.config import TrackerConfig
from hand_tracker.detector import HandDetector


class _FakeLandmarker:
    def __init__(self, result: object) -> None:
        self._result = result
        self.closed = False
        self.timestamps: list[int] = []

    def detect_for_video(self, mp_image: object, timestamp_ms: int) -> object:
        self.timestamps.append(timestamp_ms)
        return self._result

    def close(self) -> None:
        self.closed = True


def _make_raw_hand(offset_x: float = 0.0) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            x=min(1.0, max(0.0, 0.1 + offset_x + i * 0.01)),
            y=min(1.0, max(0.0, 0.2 + i * 0.02)),
            z=-0.01 * i,
        )
        for i in range(21)
    ]


def test_detector_extracts_two_hands_and_clamps_pixels() -> None:
    fake_result = SimpleNamespace(
        hand_landmarks=[_make_raw_hand(0.0), _make_raw_hand(0.4)],
        handedness=[
            [SimpleNamespace(category_name="Left", score=0.96)],
            [SimpleNamespace(category_name="Right", score=0.91)],
        ],
    )
    fake_landmarker = _FakeLandmarker(fake_result)
    detector = HandDetector(TrackerConfig(), landmarker=fake_landmarker)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    hands = detector.process(frame, timestamp_ms=10)

    assert len(hands) == 2
    assert hands[0].handedness == "Left"
    assert abs(hands[0].score - 0.96) < 1e-6
    assert len(hands[0].landmarks) == 21
    assert hands[0].landmarks[0].px == 64
    assert hands[0].landmarks[0].py == 96
    assert hands[1].handedness == "Right"

    # Non-increasing timestamp should still advance monotonically
    detector.process(frame, timestamp_ms=10)
    assert fake_landmarker.timestamps == [10, 11]

    detector.close()
    assert fake_landmarker.closed is True


def test_detector_swaps_handedness_when_mirrored() -> None:
    fake_result = SimpleNamespace(
        hand_landmarks=[_make_raw_hand(0.0), _make_raw_hand(0.4)],
        handedness=[
            [SimpleNamespace(category_name="Left", score=0.96)],
            [SimpleNamespace(category_name="Right", score=0.91)],
        ],
    )
    detector = HandDetector(TrackerConfig(), landmarker=_FakeLandmarker(fake_result))
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    unmirrored = detector.process(frame, timestamp_ms=10, mirrored=False)
    assert [h.handedness for h in unmirrored] == ["Left", "Right"]

    mirrored = detector.process(frame, timestamp_ms=20, mirrored=True)
    assert [h.handedness for h in mirrored] == ["Right", "Left"]


def test_detector_handles_empty_detections() -> None:
    fake_result = SimpleNamespace(hand_landmarks=[], handedness=[])
    detector = HandDetector(TrackerConfig(), landmarker=_FakeLandmarker(fake_result))

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    assert detector.process(frame, timestamp_ms=0) == []
    assert detector.process(np.empty((0, 0, 3), dtype=np.uint8), timestamp_ms=1) == []
