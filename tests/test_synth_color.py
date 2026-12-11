"""Colour helpers and hue_shift."""

import numpy as np
from conftest import make_clean_image

from unfilter.synth import color
from unfilter.synth.filters import FILTERS, hue_shift

RNG = np.random.default_rng(0)


def test_hsv_round_trip():
    img = make_clean_image(32, 48)
    assert np.allclose(color.hsv_to_rgb(color.rgb_to_hsv(img)), img, atol=1e-5)


def test_hsv_of_known_colours():
    rgb = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0.5]], dtype=np.float32)
    hsv = color.rgb_to_hsv(rgb)
    assert np.allclose(hsv[:, 0], [0, 1 / 3, 2 / 3, 0], atol=1e-6)
    assert np.allclose(hsv[:, 1], [1, 1, 1, 0])
    assert np.allclose(hsv[:, 2], [1, 1, 1, 0.5])


def test_set_lum_keeps_the_hue_and_takes_the_luma():
    teal = np.array([0.1, 0.75, 0.75], dtype=np.float32)
    out = color.set_lum(np.broadcast_to(teal, (5, 3)), np.linspace(0.1, 0.9, 5, dtype=np.float32))
    assert np.allclose(out @ color.LUMA, np.linspace(0.1, 0.9, 5), atol=1e-4)
    assert out.min() >= 0 and out.max() <= 1  # clip_color keeps it in gamut


def test_hue_shift_registered_and_rotates():
    assert FILTERS["hue_shift"] is hue_shift
    red = np.zeros((4, 4, 3), dtype=np.float32)
    red[..., 0] = 1.0
    out = hue_shift.apply(red, RNG, degrees=120.0)
    assert np.allclose(out.img[..., 1], 1.0) and np.allclose(out.img[..., [0, 2]], 0.0)


def test_hue_shift_back_restores_and_gray_stays():
    img = make_clean_image(32, 48)
    there = hue_shift.apply(img, RNG, degrees=73.0).img
    back = hue_shift.apply(there, RNG, degrees=-73.0).img
    assert np.allclose(back, img, atol=1e-5)
    gray = np.full((4, 4, 3), 0.4, dtype=np.float32)
    assert np.allclose(hue_shift.apply(gray, RNG, degrees=50.0).img, 0.4)
