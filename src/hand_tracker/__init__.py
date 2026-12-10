"""Real-time webcam hand and finger tracking package."""

from .app import CameraOpenError, HandTrackerApp, open_camera
from .config import TrackerConfig
from .detector import HandData, HandDetector, HandLandmark
from .gestures import (
    HoldGestureDebouncer,
    PortalGestureTracker,
    TwoHandSpinTracker,
    is_peace_sign,
    is_pinching,
    is_portal_anchor_pose,
    is_two_finger_spin_pose,
)
from .globe import EarthGlobeEffect
from .portal import DoctorStrangePortalEffect, PortalImageDeck
from .renderer import HandRenderer

__all__ = [
    "CameraOpenError",
    "DoctorStrangePortalEffect",
    "EarthGlobeEffect",
    "HandData",
    "HandDetector",
    "HandLandmark",
    "HandRenderer",
    "HandTrackerApp",
    "HoldGestureDebouncer",
    "PortalGestureTracker",
    "PortalImageDeck",
    "TrackerConfig",
    "TwoHandSpinTracker",
    "is_peace_sign",
    "is_pinching",
    "is_portal_anchor_pose",
    "is_two_finger_spin_pose",
    "open_camera",
]
