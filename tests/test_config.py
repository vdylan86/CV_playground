"""Unit tests for TrackerConfig validation and defaults."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_tracker.config import TrackerConfig


def test_default_config_values() -> None:
    cfg = TrackerConfig()
    assert cfg.camera_index == 0
    assert cfg.width == 1280
    assert cfg.height == 720
    assert cfg.max_num_hands == 2
    assert cfg.mirror is True
    assert cfg.show_fps is True
    assert cfg.show_landmark_ids is False
    assert cfg.show_globe is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"camera_index": -1},
        {"width": 0},
        {"height": -480},
        {"max_num_hands": 0},
        {"max_num_hands": 5},
        {"min_detection_confidence": -0.1},
        {"min_detection_confidence": 1.1},
        {"min_tracking_confidence": -0.01},
        {"min_tracking_confidence": 1.5},
    ],
)
def test_invalid_config_raises_value_error(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        TrackerConfig(**kwargs)
