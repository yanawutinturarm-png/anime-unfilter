"""text_overlay: big text painted over the picture."""

import numpy as np

from unfilter.synth.filters import FILTERS, text_overlay

RNG = np.random.default_rng(0)
PARAMS = {
    "text": "KEEP\nRUNNING",
    "font": "impact",
    "size": 0.25,
    "center": [0.5, 0.5],
    "angle": 0.0,
    "color": [1.0, 0.9, 0.1],
    "opacity": 1.0,
}


def test_registered():
    assert FILTERS["text_overlay"] is text_overlay


def test_text_is_painted_and_lost_elsewhere_untouched():
    black = np.zeros((200, 300, 3), dtype=np.float32)
    out = text_overlay.apply(black, RNG, **PARAMS)
    painted = out.lost_mask
    assert 0.03 < painted.mean() < 0.6
    assert np.allclose(out.img[painted].mean(axis=0), [1.0, 0.9, 0.1], atol=0.15)
    assert np.array_equal(out.img[:10], black[:10])  # far from the text: exactly unchanged


def test_missing_font_falls_back_and_angle_rotates():
    black = np.zeros((200, 300, 3), dtype=np.float32)
    fallback = text_overlay.apply(black, RNG, **(PARAMS | {"font": "no-such-font"}))
    assert fallback.lost_mask.any()
    tilted = text_overlay.apply(black, RNG, **(PARAMS | {"angle": 12.0}))
    straight = text_overlay.apply(black, RNG, **PARAMS)
    assert not np.array_equal(tilted.lost_mask, straight.lost_mask)
