"""CLI entry point for the webcam hand & finger tracker."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from hand_tracker import CameraOpenError, HandTrackerApp, TrackerConfig


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Real-time webcam hand and finger skeleton tracker.")
    p.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0, auto-scans 0-3).")
    p.add_argument("--width", type=int, default=1280, help="Capture width (default: 1280).")
    p.add_argument("--height", type=int, default=720, help="Capture height (default: 720).")
    p.add_argument("--max-hands", type=int, default=2, help="Max hands (default: 2).")
    p.add_argument("--min-detection-conf", type=float, default=0.7, help="Min detection confidence.")
    p.add_argument("--min-tracking-conf", type=float, default=0.6, help="Min tracking confidence.")
    p.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror flip.")
    p.add_argument("--show-ids", action="store_true", help="Show landmark indices (0-20).")
    a = p.parse_args(argv)
    cfg = TrackerConfig(
        camera_index=a.camera, width=a.width, height=a.height, max_num_hands=a.max_hands,
        min_detection_confidence=a.min_detection_conf, min_tracking_confidence=a.min_tracking_conf,
        mirror=not a.no_mirror, show_landmark_ids=a.show_ids,
    )
    try:
        HandTrackerApp(cfg).run()
    except CameraOpenError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
