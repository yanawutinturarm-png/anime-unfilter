"""curves: per-channel levels (black / white point) + gamma."""

import numpy as np
from conftest import make_clean_image

from unfilter.synth.filters import FILTERS, curves

RNG = np.random.default_rng(0)
IDENTITY = {"black": [0.0] * 3, "white": [1.0] * 3, "gamma": [1.0] * 3}


def test_registered():
    assert FILTERS["curves"] is curves


def test_identity_curve_changes_nothing():
    img = make_clean_image(32, 48)
    out = curves.apply(img, RNG, **IDENTITY)
    assert np.allclose(out.img, img, atol=1e-6)
    assert not out.lost_mask.any()


def test_levels_and_gamma_formula():
    px = np.array([[[0.05, 0.5, 0.95]]], dtype=np.float32)
    out = curves.apply(px, RNG, black=[0.1, 0.1, 0.1], white=[0.9, 0.9, 0.9], gamma=[1, 2, 1])
    # (x - black) / (white - black), clipped, then ** gamma
    assert np.allclose(out.img[0, 0], [0.0, 0.5**2, 1.0], atol=1e-6)


def test_clipped_pixels_are_lost():
    px = np.array([[[0.05, 0.5, 0.5]], [[0.5, 0.5, 0.5]]], dtype=np.float32)
    out = curves.apply(px, RNG, black=[0.1, 0.0, 0.0], white=[1.0, 1.0, 1.0], gamma=[1, 1, 1])
    assert out.lost_mask[:, 0].tolist() == [True, False]  # 0.05 < black point: crushed to 0


def test_flat_dark_end_of_a_steep_gamma_is_lost():
    px = np.array([[[0.01, 0.01, 0.01]], [[0.7, 0.7, 0.7]]], dtype=np.float32)
    out = curves.apply(px, RNG, black=[0.0] * 3, white=[1.0] * 3, gamma=[1.6] * 3)
    # slope = gamma * x ** (gamma - 1): 1.6 * 0.01 ** 0.6 = 0.10 < MIN_GAIN; ~1.3 at 0.7
    assert out.lost_mask[:, 0].tolist() == [True, False]
