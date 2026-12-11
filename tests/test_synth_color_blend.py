"""color_blend: the "color" blend mode in a box: layer hue/saturation, original luma."""

import numpy as np
from conftest import make_clean_image

from unfilter.synth.base import box_slices
from unfilter.synth.color import LUMA, rgb_to_hsv
from unfilter.synth.filters import FILTERS, color_blend

RNG = np.random.default_rng(0)
BOX = [0.2, 0.2, 0.8, 0.8]
TEAL = [0.1, 0.75, 0.75]


def inside(img):
    rows, cols = box_slices(BOX, img.shape)
    mask = np.zeros(img.shape[:2], dtype=bool)
    mask[rows, cols] = True
    return mask


def test_registered():
    assert FILTERS["color_blend"] is color_blend


def test_full_opacity_keeps_luma_takes_hue_and_loses_colour():
    img = make_clean_image(40, 60)
    out = color_blend.apply(img, RNG, color=TEAL, opacity=1.0, box=BOX)
    m = inside(img)
    assert np.allclose(out.img[m] @ LUMA, img[m] @ LUMA, atol=2e-3)
    hue = rgb_to_hsv(out.img[m])[:, 0]
    assert np.allclose(hue, rgb_to_hsv(np.array(TEAL, dtype=np.float32))[0], atol=0.02)
    assert np.array_equal(out.img[~m], img[~m])
    assert np.array_equal(out.lost_mask, m)


def test_half_opacity_is_still_recoverable():
    img = make_clean_image(40, 60)
    out = color_blend.apply(img, RNG, color=TEAL, opacity=0.5, box=BOX)
    assert not out.lost_mask.any()
