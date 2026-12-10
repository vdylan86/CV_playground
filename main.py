"""CLI entry point for the webcam hand & finger tracker."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly with `python main.py` without editable install
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from hand_tracker import CameraOpenError, HandTrackerApp, TrackerConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time webcam hand and finger skeleton tracker (OpenCV + MediaPipe)."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Preferred webcam index (default: 0, auto-scans 0-3 if 0 fails).",
    )
    parser.add_argument("--width", type=int, default=1280, help="Capture width (default: 1280).")
    parser.add_argument("--height", type=int, default=720, help="Capture height (default: 720).")
    parser.add_argument(
        "--max-hands",
        type=int,
        default=2,
        help="Maximum hands to track simultaneously (default: 2).",
    )
    parser.add_argument(
        "--min-detection-conf",
        type=float,
        default=0.7,
        help="Minimum hand detection confidence in [0.0, 1.0] (default: 0.7).",
    )
    parser.add_argument(
        "--min-tracking-conf",
        type=float,
        default=0.6,
        help="Minimum hand tracking confidence in [0.0, 1.0] (default: 0.6).",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal selfie-mirror flip on startup.",
    )
    parser.add_argument(
        "--show-ids",
        action="store_true",
        help="Show landmark indices (0-20) on startup.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = TrackerConfig(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        max_num_hands=args.max_hands,
        min_detection_confidence=args.min_detection_conf,
        min_tracking_confidence=args.min_tracking_conf,
        mirror=not args.no_mirror,
        show_landmark_ids=args.show_ids,
    )
    app = HandTrackerApp(config)
    try:
        app.run()
    except CameraOpenError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
