"""rgb_split: R and B moved away from G."""

import numpy as np
from conftest import make_clean_image

from unfilter.synth.filters import rgb_split


def test_green_is_untouched_and_integer_shift_is_exact():
    img = make_clean_image(64, 96)
    out = rgb_split.apply(img, np.random.default_rng(0), shift_r=[3, -2], shift_b=[0, 0])
    assert np.array_equal(out.img[..., 1], img[..., 1])
    # (dx, dy) = (3, -2): red content moves 3 px right and 2 px up.
    assert np.allclose(out.img[10:-10, 10:-10, 0], img[12:-8, 7:-13, 0], atol=1e-5)
    assert np.allclose(out.img[..., 2], img[..., 2], atol=1e-5)


def test_lost_mask_is_the_strip_that_came_from_outside():
    img = make_clean_image(64, 96)
    out = rgb_split.apply(img, np.random.default_rng(0), shift_r=[3, -2], shift_b=[0, 0])
    assert out.lost_mask[:, :3].all()  # left: red came from x < 0
    assert out.lost_mask[-2:, :].all()  # bottom: red came from below the frame
    assert not out.lost_mask[5:-5, 5:-5].any()


def test_sampled_shifts_stay_in_range():
    for seed in range(20):
        params = rgb_split.sample_params(np.random.default_rng(seed))
        for shift in (params["shift_r"], params["shift_b"]):
            assert all(abs(v) <= rgb_split.MAX_SHIFT for v in shift)
