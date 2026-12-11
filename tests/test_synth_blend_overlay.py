"""blend_overlay: a colour layer with a blend mode + opacity, on the whole image or a box."""

import numpy as np
import pytest
from conftest import make_clean_image

from unfilter.synth.base import box_slices
from unfilter.synth.filters import FILTERS, blend_overlay

RNG = np.random.default_rng(0)


def flat(value: float) -> np.ndarray:
    return np.full((8, 8, 3), value, dtype=np.float32)


def blend(img, mode, color, opacity=1.0, box=None):
    return blend_overlay.apply(img, RNG, mode=mode, color=color, opacity=opacity, box=box)


def test_registered():
    assert FILTERS["blend_overlay"] is blend_overlay


@pytest.mark.parametrize(
    ("mode", "base", "color", "expected"),
    [
        ("multiply", 0.4, 0.5, 0.2),  # a * b
        ("screen", 0.4, 0.5, 0.7),  # 1 - (1 - a)(1 - b)
        ("overlay", 0.25, 0.6, 0.3),  # dark base: 2ab
        ("overlay", 0.75, 0.6, 0.8),  # light base: 1 - 2(1 - a)(1 - b)
        ("soft_light", 0.5, 0.25, 0.375),  # (1 - 2b) a^2 + 2ba
        ("normal", 0.4, 0.9, 0.9),  # b
    ],
)
def test_blend_formulas(mode, base, color, expected):
    out = blend(flat(base), mode, [color] * 3)
    assert np.allclose(out.img, expected, atol=1e-6)


def test_opacity_mixes_with_the_original():
    out = blend(flat(0.4), "multiply", [0.5] * 3, opacity=0.5)
    assert np.allclose(out.img, 0.4 + 0.5 * (0.2 - 0.4))


def test_multiply_by_white_changes_nothing():
    img = make_clean_image(32, 48)
    out = blend(img, "multiply", [1.0, 1.0, 1.0], opacity=0.8)
    assert np.allclose(out.img, img, atol=1e-6)
    assert not out.lost_mask.any()


def test_box_limits_the_effect_and_the_loss():
    img = make_clean_image(40, 60)
    box = [0.25, 0.25, 0.75, 0.75]
    out = blend(img, "normal", [1.0, 0.0, 0.0], opacity=1.0, box=box)
    rows, cols = box_slices(box, img.shape)
    inside = np.zeros(img.shape[:2], dtype=bool)
    inside[rows, cols] = True
    assert np.allclose(out.img[inside], [1.0, 0.0, 0.0])
    assert np.array_equal(out.img[~inside], img[~inside])
    assert np.array_equal(out.lost_mask, inside)  # opaque paint: nothing left to recover


def test_near_black_multiply_is_lost_but_mild_tint_is_not():
    img = make_clean_image(32, 48)
    dark = blend(img, "multiply", [0.05, 0.05, 0.05], opacity=0.9)
    assert dark.lost_mask.all()  # gain 1 - 0.9 + 0.9 * 0.05 = 0.145 < 0.15
    mild = blend(img, "multiply", [0.8, 0.5, 0.6], opacity=0.6)
    assert not mild.lost_mask.any()  # gain >= 0.7


def test_sampled_params():
    for seed in range(30):
        p = blend_overlay.sample_params(np.random.default_rng(seed))
        assert p["mode"] in blend_overlay.MODES
        assert 0.3 <= p["opacity"] <= 1.0
        assert p["box"] is None or len(p["box"]) == 4
