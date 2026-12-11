"""vignette: radial darkening towards the corners."""

import numpy as np
from conftest import make_clean_image

from unfilter.synth.filters import FILTERS, vignette

RNG = np.random.default_rng(0)
PARAMS = {"strength": 0.6, "power": 2.0, "center": [0.5, 0.5]}


def test_registered():
    assert FILTERS["vignette"] is vignette


def test_centre_kept_corners_darkened():
    flat = np.full((101, 101, 3), 0.8, dtype=np.float32)
    out = vignette.apply(flat, RNG, **PARAMS)
    assert np.allclose(out.img[50, 50], 0.8)
    assert np.allclose(out.img[0, 0], 0.8 * (1 - 0.6), atol=1e-4)  # farthest point: r = 1
    assert not out.lost_mask.any()


def test_dividing_by_the_gain_restores():
    img = make_clean_image(40, 60)
    out = vignette.apply(img, RNG, **PARAMS)
    restored = out.img / vignette.gain_map(img.shape[:2], **PARAMS)[..., None]
    assert np.allclose(restored, img, atol=1e-5)
