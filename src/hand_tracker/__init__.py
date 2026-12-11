"""Real-time webcam hand tracking, Earth globe, and Doctor Strange portal package."""

from .app import CameraOpenError, HandTrackerApp, open_camera
from .effects import DoctorStrangePortalEffect, EarthGlobeEffect, PortalImageDeck
from .gestures import (
    PortalGestureTracker,
    TwoHandSpinTracker,
    is_pinching,
    is_portal_anchor_pose,
    is_two_finger_spin_pose,
)
from .vision import HandData, HandDetector, HandLandmark, HandRenderer, TrackerConfig, resource_path

__all__ = [
    "CameraOpenError", "DoctorStrangePortalEffect", "EarthGlobeEffect",
    "HandData", "HandDetector", "HandLandmark", "HandRenderer", "HandTrackerApp",
    "PortalGestureTracker", "PortalImageDeck", "TrackerConfig", "TwoHandSpinTracker",
    "is_pinching", "is_portal_anchor_pose", "is_two_finger_spin_pose", "open_camera",
    "resource_path",
]
