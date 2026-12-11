"""posterize: few levels per channel, or a black/white threshold."""

import numpy as np
from conftest import make_clean_image

from unfilter.synth.filters import FILTERS, posterize

RNG = np.random.default_rng(0)


def test_registered():
    assert FILTERS["posterize"] is posterize


def test_levels():
    img = make_clean_image(32, 48)
    out = posterize.apply(img, RNG, mode="levels", levels=3, threshold=0.5)
    assert set(np.unique(out.img).round(4)) <= {0.0, 0.5, 1.0}
    assert out.lost_mask.all()


def test_threshold_is_black_and_white_on_luma():
    img = np.array([[[0.9, 0.1, 0.1], [0.2, 0.9, 0.2]]], dtype=np.float32)  # luma 0.27, 0.71
    out = posterize.apply(img, RNG, mode="threshold", levels=2, threshold=0.5)
    assert np.allclose(out.img[0, 0], 0.0) and np.allclose(out.img[0, 1], 1.0)
