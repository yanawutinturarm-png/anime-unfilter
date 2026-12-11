"""oversaturate: saturation x factor in HSV; what goes past 100% is lost."""

import numpy as np
from conftest import make_clean_image

from unfilter.synth.color import rgb_to_hsv
from unfilter.synth.filters import FILTERS, oversaturate

RNG = np.random.default_rng(0)


def test_registered():
    assert FILTERS["oversaturate"] is oversaturate


def test_saturation_scaled_hue_and_value_kept():
    px = np.array([[[0.6, 0.4, 0.4]]], dtype=np.float32)  # s = 1/3
    out = oversaturate.apply(px, RNG, factor=2.0)
    before, after = rgb_to_hsv(px)[0, 0], rgb_to_hsv(out.img)[0, 0]
    assert np.isclose(after[1], 2 / 3, atol=1e-5)
    assert np.isclose(after[0], before[0], atol=1e-5) and np.isclose(after[2], before[2])
    assert not out.lost_mask.any()


def test_gray_stays_gray_and_overflow_is_lost():
    img = np.array([[[0.5, 0.5, 0.5], [0.8, 0.2, 0.2]]], dtype=np.float32)  # s = 0 and 0.75
    out = oversaturate.apply(img, RNG, factor=2.0)
    assert np.allclose(out.img[0, 0], 0.5)
    assert out.lost_mask[0].tolist() == [False, True]  # 0.75 * 2 > 1: clipped
    assert np.isclose(rgb_to_hsv(out.img)[0, 1, 1], 1.0)


def test_factor_range():
    for seed in range(20):
        assert 1.3 <= oversaturate.sample_params(np.random.default_rng(seed))["factor"] <= 2.5
    assert make_clean_image(8, 8).shape == (8, 8, 3)
