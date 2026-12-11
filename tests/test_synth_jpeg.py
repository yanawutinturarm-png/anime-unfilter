"""jpeg: re-encode at low quality; blocks that changed a lot are lost."""

import numpy as np
from conftest import make_clean_image

from unfilter.synth.filters import FILTERS, jpeg

RNG = np.random.default_rng(0)


def test_registered():
    assert FILTERS["jpeg"] is jpeg


def test_high_quality_barely_changes_and_loses_nothing():
    img = make_clean_image(64, 96)
    out = jpeg.apply(img, RNG, quality=95)
    # Even at 95, JPEG stores colour at half resolution (4:2:0, like Pinterest uploads); on
    # this very saturated test picture that alone is ~0.018 mean error.
    assert np.abs(out.img - img).mean() < 0.03
    assert not out.lost_mask.any()


def test_very_low_quality_loses_detailed_blocks():
    img = make_clean_image(64, 96)
    img[::4] = 0.0  # fine stripes: hard for JPEG
    out = jpeg.apply(img, RNG, quality=5)
    assert out.lost_mask.any()
    assert out.lost_mask.reshape(8, 8, 12, 8).all(axis=(1, 3)).sum() >= 1  # whole 8x8 blocks
