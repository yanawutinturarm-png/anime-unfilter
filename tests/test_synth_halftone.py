"""halftone: a periodic dot screen multiplied over the picture."""

import numpy as np

from unfilter.synth.filters import FILTERS, halftone

GRAY = np.full((128, 128, 3), 0.6, dtype=np.float32)


def test_registered():
    assert FILTERS["halftone"] is halftone


def test_dot_period_shows_up_in_the_spectrum():
    out = halftone.apply(
        GRAY,
        np.random.default_rng(0),
        period=8.0,
        angle=0.0,
        dot=0.35,
        strength=0.5,
        color=[0.0, 0.0, 0.0],
    )
    luma = out.img.mean(axis=-1)
    spectrum = np.abs(np.fft.fft2(luma - luma.mean()))
    fy, fx = np.unravel_index(np.argmax(spectrum), spectrum.shape)
    # Dots every 8 px on a 128 px image -> strongest frequency is 128 / 8 = 16 cycles.
    assert {min(fy, 128 - fy), min(fx, 128 - fx)} <= {0, 16}
    assert max(min(fy, 128 - fy), min(fx, 128 - fx)) == 16


def test_darkening_matches_dot_coverage():
    out = halftone.apply(
        GRAY,
        np.random.default_rng(0),
        period=10.0,
        angle=30.0,
        dot=0.3,
        strength=0.5,
        color=[0.0, 0.0, 0.0],
    )
    coverage = np.pi * 0.3**2  # dot area / cell area
    expected = 0.6 * (1 - 0.5 * coverage)
    assert abs(out.img.mean() - expected) < 0.01


def test_colored_dots_only_darken_the_other_channels():
    out = halftone.apply(
        GRAY,
        np.random.default_rng(0),
        period=8.0,
        angle=0.0,
        dot=0.4,
        strength=0.6,
        color=[1.0, 1.0, 0.0],  # yellow dots: red and green pass, blue is darkened
    )
    assert np.allclose(out.img[..., :2], 0.6, atol=1e-6)
    assert out.img[..., 2].min() < 0.4
