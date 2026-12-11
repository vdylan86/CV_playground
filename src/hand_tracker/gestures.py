"""Hand gesture classification, globe spin velocity, and portal timer."""

from __future__ import annotations

from collections import deque
import math

from .vision import HandData, HandLandmark


def _dist(a: HandLandmark, b: HandLandmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def palm_size(hand: HandData) -> float:
    """Return normalized palm scale (wrist 0 to middle-finger MCP 9)."""
    return _dist(hand.landmarks[0], hand.landmarks[9]) if len(hand.landmarks) >= 10 else 0.0


def _finger_ratios(hand: HandData) -> tuple[float, float, float, float, float, float] | None:
    """Return (index, middle, ring, pinky extension ratios, thumb_ext, tip_spread)."""
    if len(hand.landmarks) < 21:
        return None
    scale = palm_size(hand)
    if scale <= 1e-6:
        return None
    w = hand.landmarks[0]
    ratios = tuple(
        _dist(w, hand.landmarks[tip]) / max(_dist(w, hand.landmarks[pip]), 1e-6)
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
    )
    return (*ratios, _dist(w, hand.landmarks[4]) / scale, _dist(hand.landmarks[8], hand.landmarks[12]) / scale)


def is_pinching(hand: HandData, threshold: float = 0.38) -> bool:
    """Return True when thumb tip (4) and index tip (8) are pinched together."""
    scale = palm_size(hand)
    return len(hand.landmarks) >= 21 and scale > 1e-6 and (_dist(hand.landmarks[4], hand.landmarks[8]) / scale) < threshold


def is_two_finger_spin_pose(hand: HandData, max_tip_spread: float = 0.35) -> bool:
    """Return True when index & middle fingers are extended close together."""
    r = _finger_ratios(hand)
    return r is not None and not is_pinching(hand) and r[0] > 1.15 and r[1] > 1.15 and r[2] <= 1.15 and r[3] <= 1.15 and r[5] < max_tip_spread


def is_portal_anchor_pose(hand: HandData) -> bool:
    """Return True for the stationary anchor hand pose (index & middle spread, thumb tucked)."""
    r = _finger_ratios(hand)
    return r is not None and r[0] >= 1.15 and r[1] >= 1.01 and r[5] >= 0.30 and r[2] < 0.65 and r[3] < 0.65 and r[4] < 0.55


def _is_portal_circle_pose(hand: HandData) -> bool:
    r = _finger_ratios(hand)
    return r is not None and not is_pinching(hand) and r[0] >= 1.03 and r[1] >= 1.03 and r[2] < 0.90 and r[3] < 0.90 and r[5] < 0.55


class TwoHandSpinTracker:
    """Tracks one-hand pinch lock + smoothed velocity of two-finger spin hand."""

    def __init__(self, pinch_threshold: float = 0.38, smoothing: float = 0.45) -> None:
        self.pinch_threshold = pinch_threshold
        self.smoothing = smoothing
        self._prev: tuple[float, float] | None = None
        self._vel: tuple[float, float] = (0.0, 0.0)

    def update(self, hands: list[HandData], dt: float) -> tuple[tuple[int, int] | None, tuple[float, float]]:
        pinch_idx = next((i for i, h in enumerate(hands) if is_pinching(h, self.pinch_threshold)), None)
        if pinch_idx is None:
            self._prev, self._vel = None, (0.0, 0.0)
            return None, (0.0, 0.0)
        ph = hands[pinch_idx]
        pinch_pt = ((ph.landmarks[4].px + ph.landmarks[8].px) // 2, (ph.landmarks[4].py + ph.landmarks[8].py) // 2)
        spin_hand = next((h for i, h in enumerate(hands) if i != pinch_idx), None)
        if dt <= 0.0 or spin_hand is None or not is_two_finger_spin_pose(spin_hand):
            self._prev, self._vel = None, (0.0, 0.0)
            return pinch_pt, (0.0, 0.0)
        curr = (0.5 * (spin_hand.landmarks[8].x + spin_hand.landmarks[12].x), 0.5 * (spin_hand.landmarks[8].y + spin_hand.landmarks[12].y))
        if self._prev is None:
            self._prev, self._vel = curr, (0.0, 0.0)
            return pinch_pt, (0.0, 0.0)
        a = self.smoothing
        self._vel = ((1 - a) * self._vel[0] + a * (curr[0] - self._prev[0]) / dt, (1 - a) * self._vel[1] + a * (curr[1] - self._prev[1]) / dt)
        self._prev = curr
        return pinch_pt, self._vel


class PortalGestureTracker:
    """Detects stationary anchor hand + sustained circular motion timer."""

    def __init__(self, required_seconds: float = 1.0, min_motion_speed: float = 0.08, min_span: float = 0.05, history_size: int = 60, max_missed_frames: int = 20) -> None:
        self.required_seconds, self.min_motion_speed, self.min_span, self.max_missed_frames = required_seconds, min_motion_speed, min_span, max_missed_frames
        self._points: deque[tuple[float, float]] = deque(maxlen=history_size)
        self._prev_pt: tuple[float, float] | None = None
        self._missed = 0
        self.elapsed_seconds = 0.0
        self.is_tracking = False

    def reset(self) -> None:
        self._points.clear()
        self._prev_pt, self._missed, self.elapsed_seconds, self.is_tracking = None, 0, 0.0, False

    def _miss(self) -> bool:
        self._missed += 1
        self._prev_pt = None
        if self._missed > self.max_missed_frames:
            self.reset()
        return False

    def update(self, hands: list[HandData], dt: float) -> bool:
        if len(hands) < 2 or dt <= 0.0:
            return self._miss()
        anchor_idx = next((i for i, h in enumerate(hands) if is_portal_anchor_pose(h)), None)
        if anchor_idx is None:
            return self._miss()
        circle_hand = next((h for i, h in enumerate(hands) if i != anchor_idx), None)
        if circle_hand is None or len(circle_hand.landmarks) < 13 or is_pinching(circle_hand) or (not self.is_tracking and not _is_portal_circle_pose(circle_hand)):
            return self._miss()

        self._missed, self.is_tracking = 0, True
        pt = (0.5 * (circle_hand.landmarks[8].x + circle_hand.landmarks[12].x), 0.5 * (circle_hand.landmarks[8].y + circle_hand.landmarks[12].y))
        self._points.append(pt)
        if self._prev_pt is None:
            self._prev_pt = pt
            return False
        speed = math.hypot(pt[0] - self._prev_pt[0], pt[1] - self._prev_pt[1]) / dt
        self._prev_pt = pt
        xs, ys = [p[0] for p in self._points], [p[1] for p in self._points]
        if speed >= self.min_motion_speed and max(max(xs) - min(xs), max(ys) - min(ys)) >= self.min_span:
            self.elapsed_seconds += dt
        if self.elapsed_seconds >= self.required_seconds:
            self.reset()
            return True
        return False
