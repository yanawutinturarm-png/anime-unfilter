"""invert: 1 - x on the whole image or a box."""

import numpy as np
from conftest import make_clean_image

from unfilter.synth.base import box_slices
from unfilter.synth.filters import FILTERS, invert

RNG = np.random.default_rng(0)


def test_registered():
    assert FILTERS["invert"] is invert


def test_whole_image_and_twice_is_identity():
    img = make_clean_image(32, 48)
    once = invert.apply(img, RNG, box=None).img
    assert np.allclose(once, 1 - img)
    assert np.allclose(invert.apply(once, RNG, box=None).img, img, atol=1e-6)


def test_box_only():
    img = make_clean_image(32, 48)
    box = [0.5, 0.0, 1.0, 0.5]
    out = invert.apply(img, RNG, box=box).img
    rows, cols = box_slices(box, img.shape)
    inside = np.zeros(img.shape[:2], dtype=bool)
    inside[rows, cols] = True
    assert np.allclose(out[inside], 1 - img[inside])
    assert np.array_equal(out[~inside], img[~inside])
