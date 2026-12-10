"""Configuration dataclass for the webcam hand & finger tracker."""

from dataclasses import dataclass


@dataclass
class TrackerConfig:
    """Runtime configuration for :class:`HandTrackerApp` and its components."""

    camera_index: int = 0
    width: int = 1280
    height: int = 720
    max_num_hands: int = 2
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.6
    mirror: bool = True
    show_fps: bool = True
    show_landmark_ids: bool = False
    show_globe: bool = False
    globe_radius: int = 130
    snapshots_dir: str = "snapshots"

    def __post_init__(self) -> None:
        if self.camera_index < 0:
            raise ValueError("camera_index must be >= 0")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive integers")
        if not 1 <= self.max_num_hands <= 4:
            raise ValueError("max_num_hands must be between 1 and 4")
        if not 0.0 <= self.min_detection_confidence <= 1.0:
            raise ValueError("min_detection_confidence must be between 0.0 and 1.0")
        if not 0.0 <= self.min_tracking_confidence <= 1.0:
            raise ValueError("min_tracking_confidence must be between 0.0 and 1.0")
        if self.globe_radius <= 10:
            raise ValueError("globe_radius must be > 10")
