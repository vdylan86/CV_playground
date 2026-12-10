"""Doctor Strange sling-ring portal animation with shuffled destination overlays."""

from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np

DEFAULT_PORTAL_IMAGES_DIR = Path("assets") / "portal_images"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def center_crop_square(image: np.ndarray, size: int) -> np.ndarray:
    """Center-crop ``image`` to 1:1 and resize to ``size x size``."""
    h, w = image.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    cropped = image[y0 : y0 + side, x0 : x0 + side]
    return cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)


class PortalImageDeck:
    """Shuffled bag of destination images: shows every image once before repeating."""

    def __init__(
        self,
        images_dir: Path = DEFAULT_PORTAL_IMAGES_DIR,
        target_size: int = 420,
        rng: random.Random | None = None,
    ) -> None:
        self._rng = rng or random.Random()
        self._images: list[np.ndarray] = []
        self._paths: list[Path] = []
        self._order: list[int] = []
        self._last_index: int | None = None

        if images_dir.exists():
            for path in sorted(images_dir.iterdir()):
                if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                    if img is not None and img.size > 0:
                        self._images.append(center_crop_square(img, target_size))
                        self._paths.append(path)

    def __len__(self) -> int:
        return len(self._images)

    def next_image(self) -> np.ndarray | None:
        """Return the next destination image in shuffled no-repeat order."""
        if not self._images:
            return None

        if not self._order:
            self._order = list(range(len(self._images)))
            self._rng.shuffle(self._order)
            # Avoid back-to-back repeat across reshuffle boundary
            if (
                len(self._order) > 1
                and self._last_index is not None
                and self._order[0] == self._last_index
            ):
                self._order[0], self._order[-1] = self._order[-1], self._order[0]

        idx = self._order.pop(0)
        self._last_index = idx
        return self._images[idx]


class DoctorStrangePortalEffect:
    """5-second MCU-style sling-ring portal with destination image overlay."""

    def __init__(
        self,
        duration: float = 5.0,
        max_radius: int = 210,
        images_dir: Path = DEFAULT_PORTAL_IMAGES_DIR,
        rng: random.Random | None = None,
    ) -> None:
        self.duration = duration
        self.max_radius = max_radius
        self.deck = PortalImageDeck(
            images_dir=images_dir,
            target_size=max_radius * 2,
            rng=rng,
        )
        self.active: bool = False
        self.elapsed: float = 0.0
        self._current_image: np.ndarray | None = None

        # Precompute deterministic spark particles
        spark_rng = np.random.default_rng(42)
        self._num_sparks = 140
        self._base_angles = spark_rng.uniform(0, 2 * math.pi, self._num_sparks)
        self._phases = spark_rng.uniform(0, 1, self._num_sparks)
        self._speeds = spark_rng.uniform(0.8, 2.2, self._num_sparks)
        self._radial_jitters = spark_rng.uniform(-10, 18, self._num_sparks)

    def trigger(self) -> None:
        """Open the portal with the next shuffled destination image."""
        self.active = True
        self.elapsed = 0.0
        self._current_image = self.deck.next_image()

    def update(self, dt: float) -> None:
        """Advance portal animation timer and auto-close after ``duration``."""
        if not self.active or dt <= 0.0:
            return
        self.elapsed += dt
        if self.elapsed >= self.duration:
            self.active = False
            self.elapsed = 0.0
            self._current_image = None

    def _current_scale(self) -> float:
        open_t = 0.7
        close_t = 0.7
        if self.elapsed < open_t:
            return math.sin((self.elapsed / open_t) * (math.pi / 2))
        if self.elapsed > self.duration - close_t:
            rem = max(0.0, self.duration - self.elapsed)
            return math.sin((rem / close_t) * (math.pi / 2))
        return 1.0

    def render(self, frame: np.ndarray) -> np.ndarray:
        """Render the portal and destination image onto ``frame`` when active."""
        if not self.active:
            return frame

        h, w = frame.shape[:2]
        cx, cy = w // 2, int(h * 0.52)
        scale = self._current_scale()
        radius = max(8, int(self.max_radius * scale))
        t = self.elapsed

        # 1. Composite destination image inside portal circumference with soft feathered edge
        if self._current_image is not None and radius >= 10:
            size = radius * 2
            dest_patch = cv2.resize(
                self._current_image, (size, size), interpolation=cv2.INTER_AREA
            )
            coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
            gx, gy = np.meshgrid(coords, coords)
            r = np.sqrt(gx * gx + gy * gy)
            alpha = np.clip((1.0 - r) / 0.12, 0.0, 1.0)
            alpha[r > 1.0] = 0.0
            fade = min(1.0, scale * 1.15)
            alpha = (alpha * fade)[..., None]

            x0, y0 = cx - radius, cy - radius
            x1, y1 = x0 + size, y0 + size
            fx0, fy0 = max(0, x0), max(0, y0)
            fx1, fy1 = min(w, x1), min(h, y1)
            if fx0 < fx1 and fy0 < fy1:
                px0, py0 = fx0 - x0, fy0 - y0
                px1, py1 = px0 + (fx1 - fx0), py0 + (fy1 - fy0)
                roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
                sub_alpha = alpha[py0:py1, px0:px1]
                sub_dest = dest_patch[py0:py1, px0:px1].astype(np.float32)
                frame[fy0:fy1, fx0:fx1] = np.clip(
                    sub_dest * sub_alpha + roi * (1.0 - sub_alpha), 0, 255
                ).astype(np.uint8)

        # 2. Additive glow layer: fiery orange/gold rings, mystic mandala, and tangential sparks
        glow = np.zeros_like(frame, dtype=np.float32)

        cv2.circle(glow, (cx, cy), radius, (15, 95, 255), max(4, int(18 * scale)), cv2.LINE_AA)
        cv2.circle(glow, (cx, cy), radius, (50, 175, 255), max(2, int(9 * scale)), cv2.LINE_AA)
        cv2.circle(glow, (cx, cy), radius, (190, 240, 255), max(1, int(3 * scale)), cv2.LINE_AA)

        angle_rot = t * 2.2
        inner_r = int(radius * 0.88)
        if inner_r > 20:
            for poly_offset in (angle_rot, -angle_rot * 0.8):
                pts = np.array(
                    [
                        [
                            int(cx + inner_r * math.cos(poly_offset + i * 2 * math.pi / 4)),
                            int(cy + inner_r * math.sin(poly_offset + i * 2 * math.pi / 4)),
                        ]
                        for i in range(4)
                    ],
                    dtype=np.int32,
                )
                cv2.polylines(glow, [pts], True, (30, 140, 255), 2, cv2.LINE_AA)

            for i in range(24):
                a = angle_rot * 1.4 + i * (2 * math.pi / 24)
                r0 = int(radius * 0.83)
                r1 = int(radius * 0.93)
                p0 = (int(cx + r0 * math.cos(a)), int(cy + r0 * math.sin(a)))
                p1 = (int(cx + r1 * math.cos(a)), int(cy + r1 * math.sin(a)))
                cv2.line(glow, p0, p1, (60, 185, 255), 1, cv2.LINE_AA)

        for i in range(self._num_sparks):
            life = (self._phases[i] + t * self._speeds[i]) % 1.0
            a = self._base_angles[i] + t * 3.2
            r_sp = radius + self._radial_jitters[i] * scale + life * 28.0 * scale
            tx, ty = -math.sin(a), math.cos(a)
            x0 = cx + r_sp * math.cos(a)
            y0 = cy + r_sp * math.sin(a)
            streak = (14.0 + 18.0 * (1.0 - life)) * scale
            x1 = x0 + tx * streak
            y1 = y0 + ty * streak
            fade_sp = 1.0 - life
            color = (30 * fade_sp, 150 * fade_sp, 255 * fade_sp)
            cv2.line(
                glow,
                (int(x0), int(y0)),
                (int(x1), int(y1)),
                color,
                2 if fade_sp > 0.5 else 1,
                cv2.LINE_AA,
            )

        bloom = cv2.GaussianBlur(glow, (0, 0), sigmaX=4.0, sigmaY=4.0)
        frame[:] = np.clip(
            frame.astype(np.float32) + glow * 0.9 + bloom * 0.7, 0, 255
        ).astype(np.uint8)
        return frame
