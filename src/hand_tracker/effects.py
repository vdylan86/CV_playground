"""Interactive 3D Earth globe and Doctor Strange portal visual effects."""

from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np

from .vision import resource_path

DEFAULT_TEXTURE_PATH = resource_path("assets/earth_texture.jpg")
DEFAULT_PORTAL_IMAGES_DIR = resource_path("assets/portal_images")


def _load_earth_texture(texture_path: Path) -> np.ndarray:
    if texture_path.exists():
        img = cv2.imread(str(texture_path), cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            return cv2.resize(img, (1024, 512), interpolation=cv2.INTER_AREA)
    u = np.linspace(-math.pi, math.pi, 512, endpoint=False)[None, :]
    v = np.linspace(-math.pi / 2, math.pi / 2, 256)[:, None]
    tex = np.full((256, 512, 3), (135, 70, 20), dtype=np.uint8)
    tex[0.55 * np.sin(2 * u + 0.4) * np.cos(2.5 * v) + 0.3 * np.cos(4 * u - 1.1) * np.cos(3 * v + 0.5) > 0.14] = (65, 135, 55)
    tex[np.abs(v[:, 0]) > 1.25] = (235, 235, 240)
    return tex


class EarthGlobeEffect:
    """3D textured Earth globe with speed-driven spin and exponential friction."""

    def __init__(self, radius: int = 130, visible: bool = False, friction: float = 0.7, spin_gain: float = 16.0, min_finger_speed: float = 0.12, texture_path: Path = DEFAULT_TEXTURE_PATH) -> None:
        if radius <= 10:
            raise ValueError("radius must be > 10")
        self.radius, self.visible, self.friction, self.spin_gain, self.min_finger_speed = radius, visible, friction, spin_gain, min_finger_speed
        self._texture = _load_earth_texture(texture_path)
        self._tex_h, self._tex_w = self._texture.shape[:2]

        self._size = radius * 2 + 1
        c = np.linspace(-1.0, 1.0, self._size, dtype=np.float32)
        gx, gy = np.meshgrid(c, c)
        self._mask = (gx * gx + gy * gy) <= 1.0
        self._nx, self._ny = gx[self._mask], gy[self._mask]
        self._nz = np.sqrt(np.maximum(0.0, 1.0 - self._nx ** 2 - self._ny ** 2))
        diffuse = np.maximum(0.0, self._nx * -0.42 + self._ny * -0.32 + self._nz * 0.85)
        self._shade = (0.30 + 0.75 * diffuse).astype(np.float32)[:, None]
        self._rim = (np.power(np.clip(1.0 - self._nz, 0.0, 1.0), 3.0) * 0.55).astype(np.float32)
        self.yaw, self.pitch, self.vel_yaw, self.vel_pitch = 0.0, 0.2, 0.4, 0.0

    def toggle(self) -> bool:
        self.visible = not self.visible
        return self.visible

    def apply_finger_velocity(self, vx: float, vy: float, dt: float) -> None:
        if not self.visible or dt <= 0.0:
            return
        speed = math.hypot(vx, vy)
        if speed < self.min_finger_speed:
            return
        scale = self.spin_gain * ((speed - self.min_finger_speed) ** 1.4) / speed
        self.vel_yaw = max(-18.0, min(18.0, self.vel_yaw + vx * scale * dt))
        self.vel_pitch = max(-10.0, min(10.0, self.vel_pitch + vy * scale * dt))

    def update(self, dt: float) -> None:
        if dt <= 0.0:
            return
        self.yaw = (self.yaw + self.vel_yaw * dt) % (2.0 * math.pi)
        self.pitch = max(-1.25, min(1.25, self.pitch + self.vel_pitch * dt))
        damp = math.exp(-self.friction * dt)
        self.vel_yaw = 0.0 if abs(self.vel_yaw * damp) < 1e-4 else self.vel_yaw * damp
        self.vel_pitch = 0.0 if abs(self.vel_pitch * damp) < 1e-4 else self.vel_pitch * damp

    def render(self, frame: np.ndarray, center: tuple[int, int] | None = None) -> np.ndarray:
        if not self.visible:
            return frame
        h, w = frame.shape[:2]
        cx, cy = center or (w // 2, int(h * 0.48))
        half = self._size // 2
        x0, y0 = cx - half, cy - half
        fx0, fy0, fx1, fy1 = max(0, x0), max(0, y0), min(w, x0 + self._size), min(h, y0 + self._size)
        if fx0 >= fx1 or fy0 >= fy1:
            return frame

        cp, sp, cyaw, syaw = math.cos(-self.pitch), math.sin(-self.pitch), math.cos(-self.yaw), math.sin(-self.yaw)
        y1, z1 = self._ny * cp - self._nz * sp, self._ny * sp + self._nz * cp
        rx, rz = self._nx * cyaw + z1 * syaw, -self._nx * syaw + z1 * cyaw
        u = np.mod((np.arctan2(rx, rz) / (2.0 * math.pi) + 0.5) * self._tex_w, self._tex_w).astype(np.int32)
        v = np.clip(((np.arcsin(np.clip(y1, -1.0, 1.0)) / math.pi + 0.5) * self._tex_h).astype(np.int32), 0, self._tex_h - 1)
        lit = self._texture[v, u].astype(np.float32) * self._shade
        lit[:, 0] += self._rim * 220.0
        lit[:, 1] += self._rim * 140.0
        lit[:, 2] += self._rim * 40.0

        patch = np.zeros((self._size, self._size, 3), dtype=np.uint8)
        patch[self._mask] = np.clip(lit, 0, 255).astype(np.uint8)
        sub_mask = self._mask[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0]
        frame[fy0:fy1, fx0:fx1][sub_mask] = patch[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0][sub_mask]
        return frame


class PortalImageDeck:
    """Shuffled destination bag: shows every image once before repeating."""

    def __init__(self, images_dir: Path = DEFAULT_PORTAL_IMAGES_DIR, target_size: int = 420, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()
        self._images: list[np.ndarray] = []
        self._order: list[int] = []
        self._last_idx: int | None = None
        if images_dir.exists():
            for p in sorted(images_dir.iterdir()):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                    if img is not None and img.size > 0:
                        ih, iw = img.shape[:2]
                        s = min(ih, iw)
                        crop = img[(ih - s) // 2 : (ih - s) // 2 + s, (iw - s) // 2 : (iw - s) // 2 + s]
                        self._images.append(cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA))

    def __len__(self) -> int:
        return len(self._images)

    def next_image(self) -> np.ndarray | None:
        if not self._images:
            return None
        if not self._order:
            self._order = list(range(len(self._images)))
            self._rng.shuffle(self._order)
            if len(self._order) > 1 and self._last_idx is not None and self._order[0] == self._last_idx:
                self._order[0], self._order[-1] = self._order[-1], self._order[0]
        self._last_idx = self._order.pop(0)
        return self._images[self._last_idx]


class DoctorStrangePortalEffect:
    """5-second MCU sling-ring portal with shuffled destination image overlay."""

    def __init__(self, duration: float = 5.0, max_radius: int = 210, images_dir: Path = DEFAULT_PORTAL_IMAGES_DIR, rng: random.Random | None = None) -> None:
        self.duration, self.max_radius = duration, max_radius
        self.deck = PortalImageDeck(images_dir=images_dir, target_size=max_radius * 2, rng=rng)
        self.active, self.elapsed, self._current_image = False, 0.0, None
        sr = np.random.default_rng(42)
        self._sparks = (sr.uniform(0, 2 * math.pi, 140), sr.uniform(0, 1, 140), sr.uniform(0.8, 2.2, 140), sr.uniform(-10, 18, 140))

    def trigger(self) -> None:
        self.active, self.elapsed, self._current_image = True, 0.0, self.deck.next_image()

    def update(self, dt: float) -> None:
        if not self.active or dt <= 0.0:
            return
        self.elapsed += dt
        if self.elapsed >= self.duration:
            self.active, self.elapsed, self._current_image = False, 0.0, None

    def render(self, frame: np.ndarray) -> np.ndarray:
        if not self.active:
            return frame
        h, w = frame.shape[:2]
        cx, cy, t = w // 2, int(h * 0.52), self.elapsed
        scale = math.sin((t / 0.7) * (math.pi / 2)) if t < 0.7 else (math.sin((max(0.0, self.duration - t) / 0.7) * (math.pi / 2)) if t > self.duration - 0.7 else 1.0)
        radius = max(8, int(self.max_radius * scale))

        if self._current_image is not None and radius >= 10:
            size = radius * 2
            c = np.linspace(-1.0, 1.0, size, dtype=np.float32)
            gx, gy = np.meshgrid(c, c)
            r = np.sqrt(gx * gx + gy * gy)
            alpha = (np.where(r <= 1.0, np.clip((1.0 - r) / 0.12, 0.0, 1.0), 0.0) * min(1.0, scale * 1.15))[..., None]
            x0, y0 = cx - radius, cy - radius
            fx0, fy0, fx1, fy1 = max(0, x0), max(0, y0), min(w, x0 + size), min(h, y0 + size)
            if fx0 < fx1 and fy0 < fy1:
                dest = cv2.resize(self._current_image, (size, size), interpolation=cv2.INTER_AREA)
                a_sub = alpha[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0]
                d_sub = dest[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0].astype(np.float32)
                frame[fy0:fy1, fx0:fx1] = np.clip(d_sub * a_sub + frame[fy0:fy1, fx0:fx1].astype(np.float32) * (1.0 - a_sub), 0, 255).astype(np.uint8)

        glow = np.zeros_like(frame, dtype=np.float32)
        for col, thk in (((15, 95, 255), max(4, int(18 * scale))), ((50, 175, 255), max(2, int(9 * scale))), ((190, 240, 255), max(1, int(3 * scale)))):
            cv2.circle(glow, (cx, cy), radius, col, thk, cv2.LINE_AA)

        rot, inner_r = t * 2.2, int(radius * 0.88)
        if inner_r > 20:
            for off in (rot, -rot * 0.8):
                pts = np.array([[int(cx + inner_r * math.cos(off + i * math.pi / 2)), int(cy + inner_r * math.sin(off + i * math.pi / 2))] for i in range(4)], dtype=np.int32)
                cv2.polylines(glow, [pts], True, (30, 140, 255), 2, cv2.LINE_AA)
            for i in range(24):
                a = rot * 1.4 + i * (math.pi / 12)
                cv2.line(glow, (int(cx + int(radius * 0.83) * math.cos(a)), int(cy + int(radius * 0.83) * math.sin(a))), (int(cx + int(radius * 0.93) * math.cos(a)), int(cy + int(radius * 0.93) * math.sin(a))), (60, 185, 255), 1, cv2.LINE_AA)

        angles, phases, speeds, jitters = self._sparks
        for i in range(140):
            life = (phases[i] + t * speeds[i]) % 1.0
            a, r_sp, fade = angles[i] + t * 3.2, radius + jitters[i] * scale + life * 28.0 * scale, 1.0 - life
            x0_s, y0_s = cx + r_sp * math.cos(a), cy + r_sp * math.sin(a)
            streak = (14.0 + 18.0 * fade) * scale
            cv2.line(glow, (int(x0_s), int(y0_s)), (int(x0_s - math.sin(a) * streak), int(y0_s + math.cos(a) * streak)), (30 * fade, 150 * fade, 255 * fade), 2 if fade > 0.5 else 1, cv2.LINE_AA)

        bloom = cv2.GaussianBlur(glow, (0, 0), sigmaX=4.0, sigmaY=4.0)
        frame[:] = np.clip(frame.astype(np.float32) + glow * 0.9 + bloom * 0.7, 0, 255).astype(np.uint8)
        return frame
