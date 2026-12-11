"""gradient_map: luma -> a ramp of 2-3 colours (duotone / tritone)."""

import numpy as np

from unfilter.synth.filters import FILTERS, gradient_map

RNG = np.random.default_rng(0)
BLACK, YELLOW, WHITE = [0.0, 0.0, 0.0], [1.0, 0.9, 0.1], [1.0, 1.0, 1.0]


def test_registered():
    assert FILTERS["gradient_map"] is gradient_map


def test_ramp_endpoints_and_middle():
    grays = np.array([[[0.0] * 3, [0.3] * 3, [0.6] * 3, [1.0] * 3]], dtype=np.float32)
    out = gradient_map.apply(grays, RNG, colors=[BLACK, YELLOW, WHITE], positions=[0.0, 0.6, 1.0])
    assert np.allclose(out.img[0, 0], BLACK)
    assert np.allclose(out.img[0, 1], np.array(YELLOW) * 0.5)  # halfway black -> yellow
    assert np.allclose(out.img[0, 2], YELLOW)
    assert np.allclose(out.img[0, 3], WHITE)
    assert out.lost_mask.all()  # every original colour is gone


def test_sampled_ramp_has_2_or_3_stops():
    for seed in range(20):
        p = gradient_map.sample_params(np.random.default_rng(seed))
        assert len(p["colors"]) == len(p["positions"]) in (2, 3)
        assert p["positions"][0] == 0.0 and p["positions"][-1] == 1.0
