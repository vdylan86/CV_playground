"""Main webcam capture, tracking loop, and keyboard interaction."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import cv2

from .effects import DoctorStrangePortalEffect, EarthGlobeEffect
from .gestures import PortalGestureTracker, TwoHandSpinTracker
from .vision import HandDetector, HandRenderer, TrackerConfig


class CameraOpenError(RuntimeError):
    """Raised when no webcam can be opened."""


def open_camera(preferred_index: int, width: int, height: int) -> tuple[cv2.VideoCapture, int]:
    """Open preferred webcam, scanning indices 0..3 as fallback if 0 fails."""
    candidates = [preferred_index, 1, 2, 3] if preferred_index == 0 else [preferred_index]
    for idx in candidates:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            return cap, idx
        cap.release()
    raise CameraOpenError(f"Could not open webcam (tried indices {candidates}).")


class HandTrackerApp:
    """Coordinates webcam capture, hand tracking, gestures, and visual effects."""

    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self.mirror = config.mirror
        self.show_landmark_ids = config.show_landmark_ids

    def run(self) -> None:
        cap, active_idx = open_camera(self.config.camera_index, self.config.width, self.config.height)
        print(f"Webcam opened on camera index {active_idx}.")
        detector, renderer = HandDetector(self.config), HandRenderer(self.config)
        globe = EarthGlobeEffect(radius=self.config.globe_radius, visible=self.config.show_globe)
        spin_tracker, portal = TwoHandSpinTracker(), DoctorStrangePortalEffect(duration=5.0)
        portal_tracker = PortalGestureTracker(required_seconds=1.0)
        prev_time = start_time = time.perf_counter()
        fps = 0.0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if self.mirror:
                    frame = cv2.flip(frame, 1)

                now = time.perf_counter()
                dt = max(now - prev_time, 1e-6)
                fps = (1.0 / dt) if fps == 0.0 else (0.85 * fps + 0.15 / dt)
                prev_time = now

                hands = detector.process(frame, timestamp_ms=int((now - start_time) * 1000), mirrored=self.mirror)
                pinch_pt, (vx, vy) = spin_tracker.update(hands, dt=dt)
                if pinch_pt is not None:
                    globe.apply_finger_velocity(vx, vy, dt)
                globe.update(dt)

                if not portal.active and portal_tracker.update(hands, dt=dt):
                    portal.trigger()
                portal.update(dt)

                globe.render(frame)
                portal.render(frame)
                annotated = renderer.draw(
                    frame, hands, fps=fps, show_landmark_ids=self.show_landmark_ids, mirror=self.mirror,
                    globe_visible=globe.visible, pinch_point=pinch_pt,
                    portal_seconds=portal_tracker.elapsed_seconds if portal_tracker.is_tracking else None,
                )
                cv2.imshow("Hand & Finger Tracker", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("m"):
                    self.mirror = not self.mirror
                elif key == ord("l"):
                    self.show_landmark_ids = not self.show_landmark_ids
                elif key == ord("g"):
                    globe.toggle()
                elif key == ord("s"):
                    out = Path(self.config.snapshots_dir)
                    out.mkdir(parents=True, exist_ok=True)
                    p = out / f"hand_snapshot_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
                    cv2.imwrite(str(p), annotated)
                    print(f"Saved snapshot: {p}")
        finally:
            cap.release()
            detector.close()
            cv2.destroyAllWindows()
