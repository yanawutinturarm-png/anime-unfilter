"""bloom: blurred highlights added back (glow); clipped glow is lost."""

import numpy as np

from unfilter.synth.filters import FILTERS, bloom

RNG = np.random.default_rng(0)
PARAMS = {"threshold": 0.7, "sigma": 4.0, "intensity": 1.0}


def test_registered():
    assert FILTERS["bloom"] is bloom


def test_dark_image_does_not_glow():
    dark = np.full((30, 30, 3), 0.4, dtype=np.float32)
    out = bloom.apply(dark, RNG, **PARAMS)
    assert np.array_equal(out.img, dark) and not out.lost_mask.any()


def test_highlight_glows_into_its_neighbours():
    img = np.full((41, 41, 3), 0.2, dtype=np.float32)
    img[18:23, 18:23] = 1.0
    out = bloom.apply(img, RNG, **PARAMS)
    assert out.img[20, 27, 0] > 0.25  # 5 px away from the bright square
    assert out.lost_mask[20, 20]  # the white square itself clipped
    assert not out.lost_mask[0, 0]
