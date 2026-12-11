"""chromatic_aberration: R and B scaled about the centre (radial colour fringes)."""

import numpy as np
from conftest import make_clean_image

from unfilter.synth.filters import FILTERS, chromatic_aberration

RNG = np.random.default_rng(0)


def test_registered():
    assert FILTERS["chromatic_aberration"] is chromatic_aberration


def test_scale_one_is_identity_and_green_never_moves():
    img = make_clean_image(40, 60)
    out = chromatic_aberration.apply(img, RNG, scale_r=1.0, scale_b=1.0)
    assert np.allclose(out.img, img, atol=1e-5)
    other = chromatic_aberration.apply(img, RNG, scale_r=1.02, scale_b=0.98)
    assert np.array_equal(other.img[..., 1], img[..., 1])


def test_red_moves_outward_by_the_scale():
    img = np.zeros((101, 101, 3), dtype=np.float32)
    img[50, 90, 0] = 1.0  # 40 px right of the centre (50, 50)
    out = chromatic_aberration.apply(img, RNG, scale_r=1.025, scale_b=1.0)
    y, x = np.unravel_index(np.argmax(out.img[..., 0]), (101, 101))
    assert (y, x) == (50, 91)  # 40 * 1.025 = 41 px from the centre


def test_shrinking_loses_only_the_edge():
    img = make_clean_image(64, 96)
    out = chromatic_aberration.apply(img, RNG, scale_r=0.98, scale_b=1.0)
    assert out.lost_mask[:, 0].any() and not out.lost_mask[5:-5, 5:-5].any()
