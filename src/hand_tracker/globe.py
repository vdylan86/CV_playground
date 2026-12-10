"""Interactive 3D textured Earth globe overlay with friction physics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_TEXTURE_PATH = Path("assets") / "earth_texture.jpg"


def generate_procedural_earth_texture(width: int = 512, height: int = 256) -> np.ndarray:
    """Create a fallback equirectangular ocean/continent/grid texture (BGR)."""
    u = np.linspace(-math.pi, math.pi, width, endpoint=False)[None, :]
    v = np.linspace(-math.pi / 2, math.pi / 2, height)[:, None]

    # Smooth pseudo-continents from layered trigonometric waves
    land_signal = (
        0.55 * np.sin(2.0 * u + 0.4) * np.cos(2.5 * v)
        + 0.30 * np.cos(4.0 * u - 1.1) * np.cos(3.0 * v + 0.5)
        + 0.15 * np.sin(7.0 * u + 2.0 * v)
    )
    is_land = land_signal > 0.14
    is_polar = np.abs(v) > 1.25

    tex = np.zeros((height, width, 3), dtype=np.uint8)
    tex[:, :] = (135, 70, 20)  # Deep ocean (BGR)
    tex[is_land] = (65, 135, 55)  # Continents (BGR)
    tex[is_polar] = (235, 235, 240)  # Polar ice caps

    # Subtle lat/lon grid lines
    for lon_px in range(0, width, width // 12):
        tex[:, lon_px : lon_px + 1] = np.clip(tex[:, lon_px : lon_px + 1] + 22, 0, 255)
    for lat_px in range(0, height, height // 6):
        tex[lat_px : lat_px + 1, :] = np.clip(tex[lat_px : lat_px + 1, :] + 22, 0, 255)

    return tex


def load_earth_texture(texture_path: Path = DEFAULT_TEXTURE_PATH) -> np.ndarray:
    """Load Earth equirectangular texture from disk or fall back to procedural map."""
    if texture_path.exists():
        img = cv2.imread(str(texture_path), cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            # Resize to a fast working resolution while keeping crisp detail
            return cv2.resize(img, (1024, 512), interpolation=cv2.INTER_AREA)
    return generate_procedural_earth_texture()


@dataclass(frozen=True)
class _SphereGeometry:
    size: int
    mask: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    nz: np.ndarray
    shade: np.ndarray
    rim: np.ndarray


def _build_sphere_geometry(radius: int) -> _SphereGeometry:
    size = radius * 2 + 1
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    gx, gy = np.meshgrid(coords, coords)
    r2 = gx * gx + gy * gy
    mask = r2 <= 1.0

    nx = gx[mask]
    ny = gy[mask]
    nz = np.sqrt(np.maximum(0.0, 1.0 - (nx * nx + ny * ny)))

    # Directional sunlight from upper-left-front
    lx, ly, lz = -0.42, -0.32, 0.85
    l_norm = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx / l_norm, ly / l_norm, lz / l_norm

    diffuse = np.maximum(0.0, nx * lx + ny * ly + nz * lz)
    shade = (0.30 + 0.75 * diffuse).astype(np.float32)

    # Soft atmospheric rim glow near sphere horizon
    rim = np.power(np.clip(1.0 - nz, 0.0, 1.0), 3.0).astype(np.float32) * 0.55

    return _SphereGeometry(
        size=size,
        mask=mask,
        nx=nx,
        ny=ny,
        nz=nz,
        shade=shade,
        rim=rim,
    )


class EarthGlobeEffect:
    """Renders an interactive 3D Earth globe with momentum and friction."""

    def __init__(
        self,
        radius: int = 130,
        visible: bool = True,
        friction: float = 0.7,
        spin_gain: float = 16.0,
        min_finger_speed: float = 0.12,
        texture_path: Path = DEFAULT_TEXTURE_PATH,
    ) -> None:
        if radius <= 10:
            raise ValueError("radius must be > 10")
        self.radius = radius
        self.visible = visible
        self.friction = friction
        self.spin_gain = spin_gain
        self.min_finger_speed = min_finger_speed

        self._texture = load_earth_texture(texture_path)
        self._tex_h, self._tex_w = self._texture.shape[:2]
        self._geom = _build_sphere_geometry(radius)

        self.yaw: float = 0.0
        self.pitch: float = 0.2
        self.vel_yaw: float = 0.4  # Gentle initial rotation
        self.vel_pitch: float = 0.0

    def toggle(self) -> bool:
        """Toggle globe visibility and return the new state."""
        self.visible = not self.visible
        return self.visible

    def apply_finger_velocity(self, vx: float, vy: float, dt: float) -> None:
        """Accelerate globe spin based on finger speed without braking on slow-down."""
        if not self.visible or dt <= 0.0:
            return
        speed = math.hypot(vx, vy)
        if speed < self.min_finger_speed:
            return

        # Nonlinear speed response: faster finger movement produces much faster spin
        eff_speed = speed - self.min_finger_speed
        scale = self.spin_gain * (eff_speed ** 1.4) / speed
        impulse_yaw = vx * scale * dt
        impulse_pitch = vy * scale * dt

        self.vel_yaw = max(-18.0, min(18.0, self.vel_yaw + impulse_yaw))
        self.vel_pitch = max(-10.0, min(10.0, self.vel_pitch + impulse_pitch))

    def update(self, dt: float) -> None:
        """Advance globe rotation and apply exponential friction."""
        if dt <= 0.0:
            return
        self.yaw = (self.yaw + self.vel_yaw * dt) % (2.0 * math.pi)
        self.pitch = max(-1.25, min(1.25, self.pitch + self.vel_pitch * dt))

        damping = math.exp(-self.friction * dt)
        self.vel_yaw *= damping
        self.vel_pitch *= damping

        if abs(self.vel_yaw) < 1e-4:
            self.vel_yaw = 0.0
        if abs(self.vel_pitch) < 1e-4:
            self.vel_pitch = 0.0

    def render(self, frame: np.ndarray, center: tuple[int, int] | None = None) -> np.ndarray:
        """Composite the 3D Earth globe onto ``frame`` when visible."""
        if not self.visible:
            return frame

        h, w = frame.shape[:2]
        cx, cy = center if center is not None else (w // 2, int(h * 0.48))

        size = self._geom.size
        half = size // 2
        x0, y0 = cx - half, cy - half
        x1, y1 = x0 + size, y0 + size

        # Clip to frame bounds
        fx0, fy0 = max(0, x0), max(0, y0)
        fx1, fy1 = min(w, x1), min(h, y1)
        if fx0 >= fx1 or fy0 >= fy1:
            return frame

        patch = self._render_sphere_patch()
        px0, py0 = fx0 - x0, fy0 - y0
        px1, py1 = px0 + (fx1 - fx0), py0 + (fy1 - fy0)

        sub_mask = self._geom.mask[py0:py1, px0:px1]
        roi = frame[fy0:fy1, fx0:fx1]
        roi[sub_mask] = patch[py0:py1, px0:px1][sub_mask]
        return frame

    def _render_sphere_patch(self) -> np.ndarray:
        g = self._geom
        cos_p, sin_p = math.cos(-self.pitch), math.sin(-self.pitch)
        cos_y, sin_y = math.cos(-self.yaw), math.sin(-self.yaw)

        # Rotate around X (pitch) then Y (yaw)
        y1 = g.ny * cos_p - g.nz * sin_p
        z1 = g.ny * sin_p + g.nz * cos_p

        rx = g.nx * cos_y + z1 * sin_y
        ry = y1
        rz = -g.nx * sin_y + z1 * cos_y

        lon = np.arctan2(rx, rz)
        lat = np.arcsin(np.clip(ry, -1.0, 1.0))

        u = np.mod((lon / (2.0 * math.pi) + 0.5) * self._tex_w, self._tex_w).astype(np.int32)
        v = np.clip(((lat / math.pi + 0.5) * self._tex_h).astype(np.int32), 0, self._tex_h - 1)

        sampled = self._texture[v, u].astype(np.float32)
        lit = sampled * g.shade[:, None]

        # Add subtle blue atmospheric rim glow (BGR)
        lit[:, 0] += g.rim * 220.0
        lit[:, 1] += g.rim * 140.0
        lit[:, 2] += g.rim * 40.0

        patch = np.zeros((g.size, g.size, 3), dtype=np.uint8)
        patch[g.mask] = np.clip(lit, 0, 255).astype(np.uint8)
        return patch
