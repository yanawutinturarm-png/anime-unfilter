"""sharpen: unsharp mask; clipped overshoot is lost."""

import numpy as np

from unfilter.synth.filters import FILTERS, sharpen

RNG = np.random.default_rng(0)


def test_registered():
    assert FILTERS["sharpen"] is sharpen


def test_flat_image_unchanged():
    flat = np.full((20, 20, 3), 0.5, dtype=np.float32)
    out = sharpen.apply(flat, RNG, amount=1.5, radius=2.0)
    assert np.allclose(out.img, 0.5, atol=1e-6) and not out.lost_mask.any()


def test_edges_overshoot_and_clipped_overshoot_is_lost():
    step = np.zeros((20, 40, 3), dtype=np.float32)
    step[:, 20:] = 0.9
    out = sharpen.apply(step, RNG, amount=1.5, radius=1.5)
    assert out.img[10, 20, 0] > 0.9  # bright side of the edge gets brighter...
    assert out.img[10, 19, 0] == 0.0  # ...dark side darker (clipped at 0)
    assert out.lost_mask[10, 19] and out.lost_mask[10, 20]
    assert not out.lost_mask[:, :10].any() and not out.lost_mask[:, 32:].any()
