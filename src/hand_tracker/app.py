"""Main webcam capture, tracking loop, and keyboard interaction."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import cv2

from .config import TrackerConfig
from .detector import HandDetector
from .gestures import PortalGestureTracker, TwoHandSpinTracker
from .globe import EarthGlobeEffect
from .portal import DoctorStrangePortalEffect
from .renderer import HandRenderer

WINDOW_TITLE = "Hand & Finger Tracker"


class CameraOpenError(RuntimeError):
    """Raised when no webcam can be opened."""


def open_camera(preferred_index: int, width: int, height: int) -> tuple[cv2.VideoCapture, int]:
    """Open the preferred webcam, or scan indices 0..3 as fallback if 0 fails."""
    candidates = [preferred_index]
    if preferred_index == 0:
        candidates.extend([1, 2, 3])

    for index in candidates:
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            return cap, index
        cap.release()

    raise CameraOpenError(
        f"Could not open webcam (tried indices {candidates}). "
        "Check that your camera is connected, not in use by another app, "
        "and allowed in Windows privacy settings."
    )


class HandTrackerApp:
    """Coordinates webcam capture, hand detection, rendering, and keybinds."""

    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self.mirror = config.mirror
        self.show_landmark_ids = config.show_landmark_ids

    def run(self) -> None:
        """Start the live webcam hand tracking window."""
        cap, active_index = open_camera(
            self.config.camera_index,
            self.config.width,
            self.config.height,
        )
        print(f"Webcam opened on camera index {active_index}.")

        detector = HandDetector(self.config)
        renderer = HandRenderer(self.config)
        globe = EarthGlobeEffect(
            radius=self.config.globe_radius,
            visible=self.config.show_globe,
        )
        spin_tracker = TwoHandSpinTracker()
        portal = DoctorStrangePortalEffect(duration=5.0)
        portal_tracker = PortalGestureTracker(required_seconds=1.0)

        prev_time = time.perf_counter()
        smoothed_fps = 0.0
        start_time = prev_time

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Warning: failed to read frame from webcam.")
                    break

                if self.mirror:
                    frame = cv2.flip(frame, 1)

                now = time.perf_counter()
                dt = max(now - prev_time, 1e-6)
                instant_fps = 1.0 / dt
                smoothed_fps = (
                    instant_fps
                    if smoothed_fps == 0.0
                    else (0.85 * smoothed_fps + 0.15 * instant_fps)
                )
                prev_time = now

                timestamp_ms = int((now - start_time) * 1000)
                hands = detector.process(
                    frame,
                    timestamp_ms=timestamp_ms,
                    mirrored=self.mirror,
                )

                pinch_point, (vx, vy) = spin_tracker.update(hands, dt=dt)
                if pinch_point is not None:
                    globe.apply_finger_velocity(vx, vy, dt)
                globe.update(dt)

                if not portal.active and portal_tracker.update(hands, dt=dt):
                    portal.trigger()
                portal.update(dt)

                globe.render(frame)
                portal.render(frame)
                annotated = renderer.draw(
                    frame,
                    hands,
                    fps=smoothed_fps,
                    show_landmark_ids=self.show_landmark_ids,
                    mirror=self.mirror,
                    globe_visible=globe.visible,
                    pinch_point=pinch_point,
                    portal_seconds=(
                        portal_tracker.elapsed_seconds if portal_tracker.is_tracking else None
                    ),
                )
                cv2.imshow(WINDOW_TITLE, annotated)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # 'q' or Esc
                    break
                elif key == ord("m"):
                    self.mirror = not self.mirror
                elif key == ord("l"):
                    self.show_landmark_ids = not self.show_landmark_ids
                elif key == ord("g"):
                    globe.toggle()
                elif key == ord("s"):
                    saved_path = self._save_snapshot(annotated)
                    print(f"Saved snapshot: {saved_path}")
        finally:
            cap.release()
            detector.close()
            cv2.destroyAllWindows()

    def _save_snapshot(self, frame) -> Path:
        out_dir = Path(self.config.snapshots_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_path = out_dir / f"hand_snapshot_{stamp}.png"
        cv2.imwrite(str(out_path), frame)
        return out_path
