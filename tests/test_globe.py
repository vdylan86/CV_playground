"""Unit tests for EarthGlobeEffect physics and rendering."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_tracker.globe import EarthGlobeEffect


def test_globe_spin_and_friction_decay() -> None:
    globe = EarthGlobeEffect(radius=40, visible=True, friction=2.5)
    globe.vel_yaw = 0.0
    globe.vel_pitch = 0.0

    globe.apply_finger_velocity(vx=2.0, vy=1.0, dt=0.05)
    assert globe.vel_yaw > 0.0
    assert globe.vel_pitch > 0.0

    # Slowing finger below deadzone does NOT brake existing momentum
    vy_before = globe.vel_yaw
    globe.apply_finger_velocity(vx=0.02, vy=0.0, dt=0.05)
    assert globe.vel_yaw == vy_before

    initial_vy = globe.vel_yaw
    for _ in range(120):
        globe.update(dt=0.05)

    assert globe.vel_yaw < initial_vy * 0.01
    assert globe.vel_yaw == 0.0
    assert globe.vel_pitch == 0.0


def test_faster_finger_produces_nonlinearly_faster_spin() -> None:
    # Same total displacement (0.4 screen units), moved 4x faster vs slower
    slow_globe = EarthGlobeEffect(radius=40, visible=True)
    slow_globe.vel_yaw = 0.0
    for _ in range(4):
        slow_globe.apply_finger_velocity(vx=0.5, vy=0.0, dt=0.2)

    fast_globe = EarthGlobeEffect(radius=40, visible=True)
    fast_globe.vel_yaw = 0.0
    fast_globe.apply_finger_velocity(vx=2.0, vy=0.0, dt=0.2)

    assert fast_globe.vel_yaw > slow_globe.vel_yaw * 1.5


def test_globe_default_friction_and_clamp() -> None:
    globe = EarthGlobeEffect(radius=40, visible=True)
    assert globe.friction == 0.7
    globe.vel_pitch = 100.0
    globe.update(dt=1.0)
    assert globe.pitch <= 1.25

    assert globe.toggle() is False
    assert globe.toggle() is True


def test_globe_render_modifies_frame_when_visible() -> None:
    globe = EarthGlobeEffect(radius=40, visible=True)
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    rendered = globe.render(blank.copy())
    assert rendered.shape == blank.shape
    assert np.any(rendered > 0)

    globe.toggle()
    hidden = globe.render(blank.copy())
    assert not np.any(hidden > 0)
