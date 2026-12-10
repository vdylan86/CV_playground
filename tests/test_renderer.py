"""Unit tests for HandRenderer on synthetic frames."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_tracker.config import TrackerConfig
from hand_tracker.detector import HandData, HandLandmark
from hand_tracker.renderer import HandRenderer


def _make_hand(handedness: str = "Right", x_shift: int = 0) -> HandData:
    landmarks = tuple(
        HandLandmark(
            index=i,
            x=(100 + x_shift + i * 5) / 640.0,
            y=(100 + i * 8) / 480.0,
            z=0.0,
            px=100 + x_shift + i * 5,
            py=100 + i * 8,
        )
        for i in range(21)
    )
    return HandData(landmarks=landmarks, handedness=handedness, score=0.95)


def test_renderer_draws_zero_one_and_two_hands() -> None:
    cfg = TrackerConfig()
    renderer = HandRenderer(cfg)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)

    out_zero = renderer.draw(blank, [], fps=30.0)
    assert out_zero.shape == blank.shape
    assert out_zero.dtype == blank.dtype
    assert np.any(out_zero > 0)  # HUD bar drawn
    assert not np.any(blank > 0)  # Original frame untouched

    out_one = renderer.draw(blank, [_make_hand("Left")], fps=29.5, show_landmark_ids=True)
    assert out_one.shape == blank.shape
    assert np.sum(out_one > 0) > np.sum(out_zero > 0)

    out_two = renderer.draw(
        blank,
        [_make_hand("Left", 0), _make_hand("Right", 200)],
        fps=28.0,
        show_landmark_ids=False,
    )
    assert np.sum(out_two > 0) > np.sum(out_one > 0)
