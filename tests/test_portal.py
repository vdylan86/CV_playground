"""Unit tests for DoctorStrangePortalEffect and PortalImageDeck."""

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_tracker.portal import DoctorStrangePortalEffect, PortalImageDeck


def test_portal_image_deck_shows_all_images_before_repeating() -> None:
    deck = PortalImageDeck(rng=random.Random(123))
    assert len(deck) == 5

    first_cycle = [deck.next_image() for _ in range(5)]
    assert all(img is not None for img in first_cycle)
    # Every image in the first cycle is distinct
    hashes_1 = {img.tobytes() for img in first_cycle if img is not None}
    assert len(hashes_1) == 5

    second_cycle = [deck.next_image() for _ in range(5)]
    hashes_2 = {img.tobytes() for img in second_cycle if img is not None}
    assert len(hashes_2) == 5
    # No back-to-back repeat across reshuffle boundary
    assert first_cycle[-1].tobytes() != second_cycle[0].tobytes()


def test_portal_lifecycle_and_auto_close() -> None:
    portal = DoctorStrangePortalEffect(duration=5.0, max_radius=120)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)

    assert portal.active is False
    assert not np.any(portal.render(blank.copy()) > 0)

    portal.trigger()
    assert portal.active is True
    portal.update(dt=1.5)
    assert portal.active is True

    rendered = portal.render(blank.copy())
    assert rendered.shape == blank.shape
    assert np.any(rendered > 0)

    # Auto-closes after 5.0 seconds
    portal.update(dt=3.6)
    assert portal.active is False
    assert not np.any(portal.render(blank.copy()) > 0)
