"""Modular hand gesture recognition and two-hand spin tracking."""

from __future__ import annotations

from collections import deque
import math

from .detector import HandData, HandLandmark


def _dist_2d(a: HandLandmark, b: HandLandmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def palm_size(hand: HandData) -> float:
    """Return normalized palm scale (wrist 0 to middle-finger MCP 9)."""
    if len(hand.landmarks) < 10:
        return 0.0
    return _dist_2d(hand.landmarks[0], hand.landmarks[9])


def is_pinching(hand: HandData, threshold: float = 0.38) -> bool:
    """Return True when thumb tip (4) and index tip (8) are pinched together."""
    if len(hand.landmarks) < 21:
        return False
    scale = palm_size(hand)
    if scale <= 1e-6:
        return False
    pinch_dist = _dist_2d(hand.landmarks[4], hand.landmarks[8])
    return (pinch_dist / scale) < threshold


def is_finger_extended(hand: HandData, tip_idx: int, pip_idx: int) -> bool:
    """Return True when a finger's tip is noticeably farther from wrist than its PIP."""
    if len(hand.landmarks) <= max(tip_idx, pip_idx):
        return False
    wrist = hand.landmarks[0]
    return _dist_2d(wrist, hand.landmarks[tip_idx]) > 1.15 * _dist_2d(
        wrist, hand.landmarks[pip_idx]
    )


def _index_and_middle_only_extended(hand: HandData) -> bool:
    if len(hand.landmarks) < 21 or is_pinching(hand):
        return False
    return (
        is_finger_extended(hand, 8, 6)
        and is_finger_extended(hand, 12, 10)
        and not is_finger_extended(hand, 16, 14)
        and not is_finger_extended(hand, 20, 18)
    )


def _index_middle_tip_spread(hand: HandData) -> float:
    scale = palm_size(hand)
    if scale <= 1e-6:
        return 0.0
    return _dist_2d(hand.landmarks[8], hand.landmarks[12]) / scale


def is_peace_sign(hand: HandData, min_tip_spread: float = 0.35) -> bool:
    """Return True for a V peace sign (index & middle extended and spread apart)."""
    if not _index_and_middle_only_extended(hand):
        return False
    return _index_middle_tip_spread(hand) >= min_tip_spread


def is_two_finger_spin_pose(hand: HandData, max_tip_spread: float = 0.35) -> bool:
    """Return True when index & middle fingers are extended close together."""
    if not _index_and_middle_only_extended(hand):
        return False
    return _index_middle_tip_spread(hand) < max_tip_spread


def is_portal_anchor_pose(hand: HandData) -> bool:
    """Return True for the stationary left-hand portal anchor pose.

    Calibrated from dr_strange_motion.mp4: index & middle extended and spread
    apart, ring & pinky tightly curled, and thumb tucked near the palm.
    """
    if len(hand.landmarks) < 21:
        return False
    scale = palm_size(hand)
    if scale <= 1e-6:
        return False

    wrist = hand.landmarks[0]
    index_ratio = _dist_2d(wrist, hand.landmarks[8]) / max(
        _dist_2d(wrist, hand.landmarks[6]), 1e-6
    )
    mid_ratio = _dist_2d(wrist, hand.landmarks[12]) / max(
        _dist_2d(wrist, hand.landmarks[10]), 1e-6
    )
    ring_ratio = _dist_2d(wrist, hand.landmarks[16]) / max(
        _dist_2d(wrist, hand.landmarks[14]), 1e-6
    )
    pinky_ratio = _dist_2d(wrist, hand.landmarks[20]) / max(
        _dist_2d(wrist, hand.landmarks[18]), 1e-6
    )
    thumb_ext = _dist_2d(wrist, hand.landmarks[4]) / scale
    tip_spread = _dist_2d(hand.landmarks[8], hand.landmarks[12]) / scale

    return (
        index_ratio >= 1.15
        and mid_ratio >= 1.01
        and tip_spread >= 0.30
        and ring_ratio < 0.65
        and pinky_ratio < 0.65
        and thumb_ext < 0.55
    )


class HoldGestureDebouncer:
    """Triggers once after a gesture is held continuously, with a cooldown."""

    def __init__(self, hold_seconds: float = 0.5, cooldown_seconds: float = 1.0) -> None:
        self.hold_seconds = hold_seconds
        self.cooldown_seconds = cooldown_seconds
        self._hold_start: float | None = None
        self._last_trigger: float = -float("inf")
        self._triggered_this_hold = False

    def update(self, active: bool, now: float) -> bool:
        """Return True on the frame the hold threshold is met."""
        if not active:
            self._hold_start = None
            self._triggered_this_hold = False
            return False

        if self._hold_start is None:
            self._hold_start = now
            return False

        held_long_enough = (now - self._hold_start) >= self.hold_seconds
        cooldown_elapsed = (now - self._last_trigger) >= self.cooldown_seconds

        if held_long_enough and cooldown_elapsed and not self._triggered_this_hold:
            self._triggered_this_hold = True
            self._last_trigger = now
            return True

        return False


class TwoHandSpinTracker:
    """Tracks one-hand pinch lock + smoothed velocity of the other hand's index tip."""

    def __init__(self, pinch_threshold: float = 0.38, smoothing: float = 0.45) -> None:
        self.pinch_threshold = pinch_threshold
        self.smoothing = smoothing
        self._prev_spin_pos: tuple[float, float] | None = None
        self._vel: tuple[float, float] = (0.0, 0.0)

    def update(
        self, hands: list[HandData], dt: float
    ) -> tuple[tuple[int, int] | None, tuple[float, float]]:
        """Return ``(pinch_point_px, (vx, vy))`` in normalized screen-units/sec."""
        pinch_idx: int | None = None
        for idx, hand in enumerate(hands):
            if is_pinching(hand, threshold=self.pinch_threshold):
                pinch_idx = idx
                break

        if pinch_idx is None:
            self._reset_motion()
            return None, (0.0, 0.0)

        pinch_hand = hands[pinch_idx]
        pinch_point = (
            (pinch_hand.landmarks[4].px + pinch_hand.landmarks[8].px) // 2,
            (pinch_hand.landmarks[4].py + pinch_hand.landmarks[8].py) // 2,
        )

        if len(hands) < 2 or dt <= 0.0:
            self._reset_motion()
            return pinch_point, (0.0, 0.0)

        spin_hand = next(
            (h for idx, h in enumerate(hands) if idx != pinch_idx),
            None,
        )
        if spin_hand is None or not is_two_finger_spin_pose(spin_hand):
            self._reset_motion()
            return pinch_point, (0.0, 0.0)

        curr_pos = (
            0.5 * (spin_hand.landmarks[8].x + spin_hand.landmarks[12].x),
            0.5 * (spin_hand.landmarks[8].y + spin_hand.landmarks[12].y),
        )
        if self._prev_spin_pos is None:
            self._prev_spin_pos = curr_pos
            self._vel = (0.0, 0.0)
            return pinch_point, (0.0, 0.0)

        inst_vx = (curr_pos[0] - self._prev_spin_pos[0]) / dt
        inst_vy = (curr_pos[1] - self._prev_spin_pos[1]) / dt
        alpha = self.smoothing
        vx = (1.0 - alpha) * self._vel[0] + alpha * inst_vx
        vy = (1.0 - alpha) * self._vel[1] + alpha * inst_vy

        self._prev_spin_pos = curr_pos
        self._vel = (vx, vy)
        return pinch_point, self._vel

    def _reset_motion(self) -> None:
        self._prev_spin_pos = None
        self._vel = (0.0, 0.0)


def _is_portal_circle_pose(hand: HandData) -> bool:
    """Tilt-tolerant two-finger circling pose for portal revolution tracking."""
    if len(hand.landmarks) < 21 or is_pinching(hand):
        return False
    scale = palm_size(hand)
    if scale <= 1e-6:
        return False
    wrist = hand.landmarks[0]
    index_ratio = _dist_2d(wrist, hand.landmarks[8]) / max(
        _dist_2d(wrist, hand.landmarks[6]), 1e-6
    )
    mid_ratio = _dist_2d(wrist, hand.landmarks[12]) / max(
        _dist_2d(wrist, hand.landmarks[10]), 1e-6
    )
    ring_ratio = _dist_2d(wrist, hand.landmarks[16]) / max(
        _dist_2d(wrist, hand.landmarks[14]), 1e-6
    )
    pinky_ratio = _dist_2d(wrist, hand.landmarks[20]) / max(
        _dist_2d(wrist, hand.landmarks[18]), 1e-6
    )
    tip_spread = _dist_2d(hand.landmarks[8], hand.landmarks[12]) / scale
    return (
        index_ratio >= 1.03
        and mid_ratio >= 1.03
        and ring_ratio < 0.90
        and pinky_ratio < 0.90
        and tip_spread < 0.55
    )


class PortalGestureTracker:
    """Detects stationary anchor hand + 1s of circular motion by the other hand."""

    def __init__(
        self,
        required_seconds: float = 1.0,
        min_motion_speed: float = 0.08,
        min_span: float = 0.05,
        history_size: int = 60,
        max_missed_frames: int = 20,
    ) -> None:
        self.required_seconds = required_seconds
        self.min_motion_speed = min_motion_speed
        self.min_span = min_span
        self.max_missed_frames = max_missed_frames
        self._points: deque[tuple[float, float]] = deque(maxlen=history_size)
        self._prev_pt: tuple[float, float] | None = None
        self._missed_frames: int = 0
        self.elapsed_seconds: float = 0.0
        self.is_tracking: bool = False

    def reset(self) -> None:
        """Reset accumulated portal motion timer state."""
        self._points.clear()
        self._prev_pt = None
        self._missed_frames = 0
        self.elapsed_seconds = 0.0
        self.is_tracking = False

    def _handle_missed_frame(self) -> bool:
        self._missed_frames += 1
        self._prev_pt = None
        if self._missed_frames > self.max_missed_frames:
            self.reset()
        return False

    def update(self, hands: list[HandData], dt: float) -> bool:
        """Update with current hands and dt; return True when 3s of motion completes."""
        if len(hands) < 2 or dt <= 0.0:
            return self._handle_missed_frame()

        anchor_idx: int | None = None
        for idx, hand in enumerate(hands):
            if is_portal_anchor_pose(hand):
                anchor_idx = idx
                break

        if anchor_idx is None:
            return self._handle_missed_frame()

        circle_hand = next(
            (h for idx, h in enumerate(hands) if idx != anchor_idx),
            None,
        )
        if circle_hand is None or len(circle_hand.landmarks) < 13:
            return self._handle_missed_frame()

        if not self.is_tracking and not _is_portal_circle_pose(circle_hand):
            return self._handle_missed_frame()
        if is_pinching(circle_hand):
            return self._handle_missed_frame()

        self._missed_frames = 0
        self.is_tracking = True
        pt = (
            0.5 * (circle_hand.landmarks[8].x + circle_hand.landmarks[12].x),
            0.5 * (circle_hand.landmarks[8].y + circle_hand.landmarks[12].y),
        )
        self._points.append(pt)

        if self._prev_pt is None:
            self._prev_pt = pt
            return False

        speed = math.hypot(pt[0] - self._prev_pt[0], pt[1] - self._prev_pt[1]) / dt
        self._prev_pt = pt

        xs = [p[0] for p in self._points]
        ys = [p[1] for p in self._points]
        span = max(max(xs) - min(xs), max(ys) - min(ys))

        if speed >= self.min_motion_speed and span >= self.min_span:
            self.elapsed_seconds += dt

        if self.elapsed_seconds >= self.required_seconds:
            self.reset()
            return True

        return False
