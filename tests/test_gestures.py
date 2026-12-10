"""Unit tests for gesture recognition and two-hand spin tracking."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_tracker.detector import HandData, HandLandmark
from hand_tracker.gestures import (
    HoldGestureDebouncer,
    PortalGestureTracker,
    TwoHandSpinTracker,
    is_peace_sign,
    is_pinching,
    is_portal_anchor_pose,
    is_two_finger_spin_pose,
)


def _make_landmarks(
    coords: dict[int, tuple[float, float]],
    width: int = 640,
    height: int = 480,
) -> HandData:
    pts = []
    for i in range(21):
        x, y = coords.get(i, (0.5, 0.5))
        pts.append(
            HandLandmark(
                index=i,
                x=x,
                y=y,
                z=0.0,
                px=int(round(x * width)),
                py=int(round(y * height)),
            )
        )
    return HandData(landmarks=tuple(pts), handedness="Right", score=0.95)


def _pinch_hand(pinching: bool = True, index_x: float = 0.45, index_y: float = 0.40) -> HandData:
    coords = {
        0: (0.50, 0.70),  # wrist
        9: (0.50, 0.50),  # middle MCP (palm_size = 0.20)
        4: (index_x + (0.01 if pinching else 0.14), index_y),  # thumb tip
        8: (index_x, index_y),  # index tip
    }
    return _make_landmarks(coords)


def _two_finger_hand(
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    together: bool = True,
) -> HandData:
    spread = 0.02 if together else 0.12
    coords = {
        0: (0.50 + offset_x, 0.80 + offset_y),  # wrist
        9: (0.50 + offset_x, 0.60 + offset_y),  # middle MCP (palm_size = 0.20)
        4: (0.40 + offset_x, 0.65 + offset_y),  # thumb curled
        6: (0.48 + offset_x, 0.55 + offset_y),  # index PIP
        8: (0.48 - spread * 0.5 + offset_x, 0.35 + offset_y),  # index TIP
        10: (0.52 + offset_x, 0.55 + offset_y),  # middle PIP
        12: (0.52 + spread * 0.5 + offset_x, 0.35 + offset_y),  # middle TIP
        14: (0.57 + offset_x, 0.60 + offset_y),  # ring PIP
        16: (0.57 + offset_x, 0.68 + offset_y),  # ring TIP (curled)
        18: (0.62 + offset_x, 0.63 + offset_y),  # pinky PIP
        20: (0.62 + offset_x, 0.70 + offset_y),  # pinky TIP (curled)
    }
    return _make_landmarks(coords)


def _single_index_hand(offset_x: float = 0.0) -> HandData:
    coords = {
        0: (0.50 + offset_x, 0.80),
        9: (0.50 + offset_x, 0.60),
        4: (0.40 + offset_x, 0.65),
        6: (0.48 + offset_x, 0.55),
        8: (0.48 + offset_x, 0.35),  # index extended
        10: (0.52 + offset_x, 0.60),
        12: (0.52 + offset_x, 0.68),  # middle curled
        14: (0.57 + offset_x, 0.60),
        16: (0.57 + offset_x, 0.68),
        18: (0.62 + offset_x, 0.63),
        20: (0.62 + offset_x, 0.70),
    }
    return _make_landmarks(coords)


def test_is_pinching_detects_pinch_and_open() -> None:
    assert is_pinching(_pinch_hand(pinching=True)) is True
    assert is_pinching(_pinch_hand(pinching=False)) is False


def test_peace_sign_and_two_finger_spin_pose_are_distinct() -> None:
    peace = _two_finger_hand(together=False)
    spin_pose = _two_finger_hand(together=True)
    single_index = _single_index_hand()

    assert is_peace_sign(peace) is True
    assert is_two_finger_spin_pose(peace) is False

    assert is_two_finger_spin_pose(spin_pose) is True
    assert is_peace_sign(spin_pose) is False

    assert is_two_finger_spin_pose(single_index) is False
    assert is_peace_sign(_pinch_hand(pinching=True)) is False


def test_hold_gesture_debouncer_requires_hold_and_cooldown() -> None:
    debouncer = HoldGestureDebouncer(hold_seconds=0.5, cooldown_seconds=1.0)
    assert debouncer.update(True, 0.0) is False
    assert debouncer.update(True, 0.3) is False
    assert debouncer.update(True, 0.5) is True
    # Does not re-trigger during the same hold
    assert debouncer.update(True, 0.8) is False
    # Release and re-hold too soon (within 1.0s cooldown from t=0.5)
    assert debouncer.update(False, 0.9) is False
    assert debouncer.update(True, 1.0) is False
    assert debouncer.update(True, 1.49) is False
    assert debouncer.update(True, 1.5) is True


def test_two_hand_spin_tracker_requires_two_fingers_together() -> None:
    tracker = TwoHandSpinTracker(smoothing=1.0)
    pinch = _pinch_hand(pinching=True)
    spin_1 = _two_finger_hand(offset_x=0.0, offset_y=0.0, together=True)
    spin_2 = _two_finger_hand(offset_x=0.10, offset_y=0.05, together=True)

    # First frame establishes baseline
    pt, vel = tracker.update([pinch, spin_1], dt=0.1)
    assert pt is not None
    assert vel == (0.0, 0.0)

    # Second frame yields normalized velocity (screen-units/sec)
    pt2, (vx, vy) = tracker.update([pinch, spin_2], dt=0.1)
    assert pt2 is not None
    assert abs(vx - 1.0) < 1e-6  # 0.10 / 0.1
    assert abs(vy - 0.5) < 1e-6  # 0.05 / 0.1

    # Single index finger motion is ignored and resets tracker
    pt_single, vel_single = tracker.update([pinch, _single_index_hand(offset_x=0.20)], dt=0.1)
    assert pt_single is not None
    assert vel_single == (0.0, 0.0)

    # Releasing pinch resets state
    pt3, vel3 = tracker.update([_pinch_hand(pinching=False), spin_2], dt=0.1)
    assert pt3 is None
    assert vel3 == (0.0, 0.0)


def _portal_anchor_hand() -> HandData:
    coords = {
        0: (0.25, 0.66),  # wrist
        9: (0.25, 0.46),  # middle MCP (palm_size = 0.20)
        4: (0.26, 0.60),  # thumb tucked (dist = 0.06 -> 0.30 * palm)
        6: (0.29, 0.43),  # index PIP
        8: (0.30, 0.35),  # index TIP (extended)
        10: (0.23, 0.43),  # middle PIP
        12: (0.22, 0.40),  # middle TIP (extended slightly relaxed)
        14: (0.20, 0.50),  # ring PIP
        16: (0.23, 0.62),  # ring TIP (curled)
        18: (0.18, 0.54),  # pinky PIP
        20: (0.22, 0.63),  # pinky TIP (curled)
    }
    return _make_landmarks(coords)


def test_portal_anchor_pose_and_one_second_timer() -> None:
    anchor = _portal_anchor_hand()
    assert is_portal_anchor_pose(anchor) is True
    assert is_portal_anchor_pose(_two_finger_hand(together=True)) is False

    tracker = PortalGestureTracker(required_seconds=1.0)
    triggered = False
    # 1.5 seconds of circular motion at 20 fps (dt=0.05s)
    for i in range(30):
        theta = (i / 20.0) * (2.0 * math.pi)
        ox = 0.15 * math.cos(theta)
        oy = 0.15 * math.sin(theta)
        circling = _two_finger_hand(offset_x=ox, offset_y=oy, together=True)
        if tracker.update([anchor, circling], dt=0.05):
            triggered = True
            break

    assert triggered is True
    assert tracker.elapsed_seconds == 0.0  # reset after trigger

    # Holding both hands completely stationary should not trigger
    stationary_triggered = False
    still = _two_finger_hand(offset_x=0.15, offset_y=0.0, together=True)
    for _ in range(40):
        if tracker.update([anchor, still], dt=0.05):
            stationary_triggered = True
            break

    assert stationary_triggered is False


def test_portal_tracker_tolerates_brief_dropouts() -> None:
    anchor = _portal_anchor_hand()
    tracker = PortalGestureTracker(required_seconds=1.0, max_missed_frames=5)

    for i in range(12):
        theta = (i / 20.0) * (2.0 * math.pi)
        circling = _two_finger_hand(
            offset_x=0.15 * math.cos(theta),
            offset_y=0.15 * math.sin(theta),
            together=True,
        )
        tracker.update([anchor, circling], dt=0.05)

    saved_sec = tracker.elapsed_seconds
    assert saved_sec > 0.3

    # Brief 3-frame dropout preserves progress
    for _ in range(3):
        tracker.update([anchor], dt=0.05)
    assert tracker.elapsed_seconds == saved_sec

    # Prolonged dropout (> max_missed_frames=5) resets progress
    for _ in range(4):
        tracker.update([anchor], dt=0.05)
    assert tracker.elapsed_seconds == 0.0
