"""glitch_bars: horizontal bands slid sideways (wrap, smear or black fill)."""

import numpy as np
from conftest import make_clean_image

from unfilter.synth.filters import FILTERS, glitch_bars

RNG = np.random.default_rng(0)
H, W = 60, 100


def bar(**kw):
    return {"y": 0.5, "height": 10, "shift": 20, "channel": "all", "fill": "wrap"} | kw


def test_registered():
    assert FILTERS["glitch_bars"] is glitch_bars


def test_wrap_rolls_the_band_and_loses_nothing():
    img = make_clean_image(H, W)
    out = glitch_bars.apply(img, RNG, bars=[bar()])
    assert np.allclose(out.img[30:40], np.roll(img[30:40], 20, axis=1))
    assert np.array_equal(out.img[:30], img[:30]) and np.array_equal(out.img[40:], img[40:])
    assert not out.lost_mask.any()


def test_smear_repeats_the_edge_and_that_strip_is_lost():
    img = make_clean_image(H, W)
    out = glitch_bars.apply(img, RNG, bars=[bar(fill="smear", shift=-15)])
    assert np.allclose(out.img[30:40, : W - 15], img[30:40, 15:])
    assert np.allclose(out.img[30:40, W - 15 :], img[30:40, W - 1 : W])  # edge pixel repeated
    assert out.lost_mask[30:40, W - 15 :].all()
    assert out.lost_mask.sum() == 10 * 15


def test_black_fill_and_single_channel():
    img = make_clean_image(H, W)
    out = glitch_bars.apply(img, RNG, bars=[bar(fill="black", channel="r", shift=8)])
    assert np.allclose(out.img[30:40, :8, 0], 0.0)
    assert np.array_equal(out.img[..., 1:], img[..., 1:])  # green and blue untouched
    assert out.lost_mask[30:40, :8].all()


def test_sampled_bars_follow_the_phase_3_spec():
    for seed in range(20):
        for b in glitch_bars.sample_params(np.random.default_rng(seed))["bars"]:
            assert 4 <= b["height"] <= 60 and 1 <= abs(b["shift"]) <= 80
            assert b["fill"] in ("wrap", "smear", "black") and b["channel"] in "all rgb"
