"""grayscale_region: one box loses its colour (like the top-left block of sample 2)."""

import numpy as np
from conftest import make_clean_image

from unfilter.synth.base import box_slices
from unfilter.synth.filters import FILTERS, grayscale_region

BOX = [0.1, 0.2, 0.5, 0.7]


def test_registered():
    assert FILTERS["grayscale_region"] is grayscale_region


def test_box_turns_gray_keeping_luma_and_the_rest_stays():
    img = make_clean_image(50, 80)
    out = grayscale_region.apply(img, np.random.default_rng(0), box=BOX)
    rows, cols = box_slices(BOX, img.shape)
    inside = np.zeros(img.shape[:2], dtype=bool)
    inside[rows, cols] = True

    gray = out.img[inside]
    assert np.allclose(gray[:, 0], gray[:, 1]) and np.allclose(gray[:, 1], gray[:, 2])
    luma = img[inside] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    assert np.allclose(gray[:, 0], luma, atol=1e-6)  # brightness kept, colour gone
    assert np.array_equal(out.img[~inside], img[~inside])
    assert np.array_equal(out.lost_mask, inside)  # the colour there cannot come back


def test_sampled_boxes_are_20_to_60_percent():
    for seed in range(30):
        x0, y0, x1, y1 = grayscale_region.sample_params(np.random.default_rng(seed))["box"]
        assert 0.2 - 1e-3 <= x1 - x0 <= 0.6 + 1e-3
        assert 0.2 - 1e-3 <= y1 - y0 <= 0.6 + 1e-3
        assert min(x0, y0) >= 0 and max(x1, y1) <= 1
