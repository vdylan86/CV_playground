# Webcam Hand & Finger Tracker

A real-time Python desktop computer vision application using **OpenCV** and **MediaPipe HandLandmarker** to track up to 2 hands and all 21 landmarks per hand from your webcam.

## Download & Run (No Python or Coding Needed)

1. Go to this repository's **[Releases](../../releases)** page on GitHub.
2. Download **`CV_Playground-Windows.zip`** from the latest release and extract it to a folder.
3. Double-click **`CV_Playground.exe`**.
   - *If Windows SmartScreen shows a warning ("Windows protected your PC"), click **More info** → **Run anyway**.*

## Features
- **Minimalist green 21-point hand & finger skeleton** tracked in real time
- **Two-hand tracking** with `Left` / `Right` handedness labels and confidence scores
- **1280×720 (HD)** default capture resolution, mirrored selfie-view by default
- **Auto camera fallback** (tries camera `0`, then scans `1`–`3` if `0` is unavailable)
- **Interactive 3D Earth Globe** (off by default):
  - Toggle on/off with the `G` key
  - **Pinch** thumb + index on one hand to lock rotation, then extend **index + middle fingers together** on your other hand and move them to spin the globe based on speed with smooth, low-friction coasting
- **Doctor Strange Portal Gesture**:
  - Hold your stationary anchor hand (index & middle extended and spread, ring & pinky curled, thumb tucked) while circling your other hand (index + middle extended together) for **1 second**
  - Opens a 5-second portal in front of you revealing a shuffled destination image from `assets/portal_images/` (no repeats until all locations are shown), then closes automatically
- **Interactive controls**:
  - `Q` or `Esc` — Quit
  - `M` — Toggle horizontal mirror mode
  - `L` — Toggle landmark index numbers (`0`–`20`)
  - `G` — Toggle 3D Earth globe on/off
  - `S` — Save a PNG snapshot to `snapshots/`

## Setup

Activate the `opencv-python` Conda environment (Python 3.12):

```powershell
conda activate opencv-python
```

If setting up on another machine, install dependencies with:

```powershell
pip install -r requirements.txt
```

## Usage

```powershell
python main.py
```

Optional CLI flags:

```powershell
python main.py --camera 0 --width 1280 --height 720 --max-hands 2
python main.py --no-mirror --show-ids
```

Run `python main.py --help` to see all options.

## Running Tests

```powershell
pytest -v
```
