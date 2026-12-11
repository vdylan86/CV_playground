"""Consolidated unit tests for hand tracking, gestures, globe, portal, and CLI."""

import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_tracker import (
    DoctorStrangePortalEffect, EarthGlobeEffect, HandData, HandDetector,
    HandLandmark, HandRenderer, PortalGestureTracker, PortalImageDeck,
    TrackerConfig, TwoHandSpinTracker, is_pinching, is_portal_anchor_pose,
    is_two_finger_spin_pose, resource_path,
)


def _hand(coords: dict[int, tuple[float, float]], handedness: str = "Right", w: int = 640, h: int = 480) -> HandData:
    lms = tuple(
        HandLandmark(i, *coords.get(i, (0.5, 0.5)), 0.0, int(round(coords.get(i, (0.5, 0.5))[0] * w)), int(round(coords.get(i, (0.5, 0.5))[1] * h)))
        for i in range(21)
    )
    return HandData(landmarks=lms, handedness=handedness, score=0.95)


def _pinch(pinching: bool = True, ix: float = 0.45, iy: float = 0.40) -> HandData:
    return _hand({0: (0.5, 0.7), 9: (0.5, 0.5), 4: (ix + (0.01 if pinching else 0.14), iy), 8: (ix, iy)})


def _two_finger(ox: float = 0.0, oy: float = 0.0, together: bool = True) -> HandData:
    sp = 0.02 if together else 0.12
    return _hand({
        0: (0.5 + ox, 0.8 + oy), 9: (0.5 + ox, 0.6 + oy), 4: (0.4 + ox, 0.65 + oy),
        6: (0.48 + ox, 0.55 + oy), 8: (0.48 - sp * 0.5 + ox, 0.35 + oy),
        10: (0.52 + ox, 0.55 + oy), 12: (0.52 + sp * 0.5 + ox, 0.35 + oy),
        14: (0.57 + ox, 0.6 + oy), 16: (0.57 + ox, 0.68 + oy),
        18: (0.62 + ox, 0.63 + oy), 20: (0.62 + ox, 0.7 + oy),
    })


def _anchor() -> HandData:
    return _hand({
        0: (0.25, 0.66), 9: (0.25, 0.46), 4: (0.26, 0.60),
        6: (0.29, 0.43), 8: (0.30, 0.35), 10: (0.23, 0.43), 12: (0.22, 0.40),
        14: (0.20, 0.50), 16: (0.23, 0.62), 18: (0.18, 0.54), 20: (0.22, 0.63),
    }, handedness="Left")


def test_config_defaults_and_validation() -> None:
    cfg = TrackerConfig()
    assert (cfg.camera_index, cfg.width, cfg.height, cfg.max_num_hands) == (0, 1280, 720, 2)
    assert (cfg.mirror, cfg.show_fps, cfg.show_landmark_ids, cfg.show_globe) == (True, True, False, False)
    for bad in [{"camera_index": -1}, {"width": 0}, {"height": -1}, {"max_num_hands": 0}, {"max_num_hands": 5}, {"min_detection_confidence": 1.1}, {"min_tracking_confidence": -0.1}, {"globe_radius": 5}]:
        with pytest.raises(ValueError):
            TrackerConfig(**bad)


def test_detector_clamping_mirror_swap_and_empty() -> None:
    raw = [[SimpleNamespace(x=0.1 + off + i * 0.01, y=0.2 + i * 0.02, z=-0.01 * i) for i in range(21)] for off in (0.0, 0.4)]
    res = SimpleNamespace(hand_landmarks=raw, handedness=[[SimpleNamespace(category_name="Left", score=0.96)], [SimpleNamespace(category_name="Right", score=0.91)]])
    fake = SimpleNamespace(detect_for_video=lambda _img, _ts: res, close=lambda: None)
    det = HandDetector(TrackerConfig(), landmarker=fake)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    unmirrored = det.process(frame, timestamp_ms=10, mirrored=False)
    assert [h.handedness for h in unmirrored] == ["Left", "Right"]
    assert (unmirrored[0].landmarks[0].px, unmirrored[0].landmarks[0].py) == (64, 96)

    mirrored = det.process(frame, timestamp_ms=10, mirrored=True)
    assert [h.handedness for h in mirrored] == ["Right", "Left"]
    assert det.process(np.empty((0, 0, 3), dtype=np.uint8), timestamp_ms=20) == []


def test_renderer_draws_hands_pinch_and_hud() -> None:
    ren = HandRenderer(TrackerConfig())
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    out0 = ren.draw(blank, [], fps=30.0)
    out1 = ren.draw(blank, [_anchor()], fps=29.5, show_landmark_ids=True, pinch_point=(100, 100), portal_seconds=0.5)
    out2 = ren.draw(blank, [_anchor(), _two_finger()], fps=28.0)
    assert out0.shape == blank.shape and not np.any(blank > 0)
    assert np.sum(out2 > 0) > np.sum(out0 > 0) and np.sum(out1 > 0) > np.sum(out0 > 0)


def test_pinch_and_two_finger_spin_tracker() -> None:
    assert is_pinching(_pinch(True)) is True and is_pinching(_pinch(False)) is False
    assert is_two_finger_spin_pose(_two_finger(together=True)) is True
    assert is_two_finger_spin_pose(_two_finger(together=False)) is False

    tracker = TwoHandSpinTracker(smoothing=1.0)
    p = _pinch(True)
    pt, vel = tracker.update([p, _two_finger(0.0, 0.0)], dt=0.1)
    assert pt is not None and vel == (0.0, 0.0)
    _, (vx, vy) = tracker.update([p, _two_finger(0.10, 0.05)], dt=0.1)
    assert abs(vx - 1.0) < 1e-6 and abs(vy - 0.5) < 1e-6
    pt_none, vel_zero = tracker.update([_pinch(False), _two_finger(0.20, 0.05)], dt=0.1)
    assert pt_none is None and vel_zero == (0.0, 0.0)


def test_portal_gesture_timer_and_dropouts() -> None:
    anchor = _anchor()
    assert is_portal_anchor_pose(anchor) is True and is_portal_anchor_pose(_two_finger()) is False

    tracker = PortalGestureTracker(required_seconds=1.0, max_missed_frames=5)
    triggered = any(tracker.update([anchor, _two_finger(0.15 * math.cos(i * math.pi / 10), 0.15 * math.sin(i * math.pi / 10))], dt=0.05) for i in range(30))
    assert triggered is True and tracker.elapsed_seconds == 0.0

    # Stationary hands never trigger
    still = _two_finger(0.15, 0.0)
    assert not any(tracker.update([anchor, still], dt=0.05) for _ in range(40))

    # Tolerates brief dropouts, resets after prolonged dropouts
    for i in range(12):
        tracker.update([anchor, _two_finger(0.15 * math.cos(i * math.pi / 10), 0.15 * math.sin(i * math.pi / 10))], dt=0.05)
    saved = tracker.elapsed_seconds
    assert saved > 0.3
    for _ in range(3):
        tracker.update([anchor], dt=0.05)
    assert tracker.elapsed_seconds == saved
    for _ in range(4):
        tracker.update([anchor], dt=0.05)
    assert tracker.elapsed_seconds == 0.0


def test_globe_physics_toggle_and_render() -> None:
    globe = EarthGlobeEffect(radius=40, visible=True)
    assert globe.friction == 0.7
    globe.vel_yaw = globe.vel_pitch = 0.0
    globe.apply_finger_velocity(vx=2.0, vy=1.0, dt=0.05)
    assert globe.vel_yaw > 0.0 and globe.vel_pitch > 0.0

    for _ in range(320):
        globe.update(dt=0.05)
    assert globe.vel_yaw == 0.0 and globe.vel_pitch == 0.0

    slow = EarthGlobeEffect(radius=40, visible=True)
    slow.vel_yaw = 0.0
    for _ in range(4):
        slow.apply_finger_velocity(0.5, 0.0, 0.2)
    fast = EarthGlobeEffect(radius=40, visible=True)
    fast.vel_yaw = 0.0
    fast.apply_finger_velocity(2.0, 0.0, 0.2)
    assert fast.vel_yaw > slow.vel_yaw * 1.5

    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    assert np.any(globe.render(blank.copy()) > 0)
    assert globe.toggle() is False and not np.any(globe.render(blank.copy()) > 0)


def test_portal_deck_no_repeat_and_five_second_close() -> None:
    deck = PortalImageDeck(rng=random.Random(123))
    assert len(deck) == 5
    c1 = [deck.next_image() for _ in range(5)]
    c2 = [deck.next_image() for _ in range(5)]
    assert len({img.tobytes() for img in c1 if img is not None}) == 5
    assert len({img.tobytes() for img in c2 if img is not None}) == 5
    assert c1[-1].tobytes() != c2[0].tobytes()

    portal = DoctorStrangePortalEffect(duration=5.0, max_radius=120)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    portal.trigger()
    portal.update(dt=1.5)
    assert portal.active and np.any(portal.render(blank.copy()) > 0)
    portal.update(dt=3.6)
    assert not portal.active and not np.any(portal.render(blank.copy()) > 0)


def test_resource_path_resolves_source_and_meipass(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert resource_path("models/hand_landmarker.task").exists()
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert resource_path("assets/earth_texture.jpg") == tmp_path / "assets/earth_texture.jpg"
