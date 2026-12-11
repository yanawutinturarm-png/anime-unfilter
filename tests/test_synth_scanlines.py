"""scanlines: periodic darker rows."""

import numpy as np

from unfilter.synth.filters import FILTERS, scanlines


def test_registered():
    assert FILTERS["scanlines"] is scanlines


def test_only_line_rows_are_darkened():
    flat = np.full((20, 10, 3), 0.5, dtype=np.float32)
    out = scanlines.apply(
        flat, np.random.default_rng(0), period=4, thickness=1, strength=0.4, offset=1
    )
    rows = out.img[:, 0, 0]
    dark = np.arange(20) % 4 == 1  # offset 1, every 4th row
    assert np.allclose(rows[dark], 0.3)  # 0.5 * (1 - 0.4)
    assert np.allclose(rows[~dark], 0.5)


def test_thick_lines():
    flat = np.full((12, 4, 3), 1.0, dtype=np.float32)
    out = scanlines.apply(
        flat, np.random.default_rng(0), period=6, thickness=2, strength=0.5, offset=0
    )
    assert np.allclose(out.img[:, 0, 0], [0.5, 0.5, 1, 1, 1, 1] * 2)


def test_sampled_lines_never_cover_whole_period():
    for seed in range(30):
        p = scanlines.sample_params(np.random.default_rng(seed))
        assert 1 <= p["thickness"] < p["period"]
        assert 0 <= p["offset"] < p["period"]
