"""rgb_split: move the red and blue channels away from green (chromatic aberration look).

Invertible: shift the channels back. Only the thin strip at the edge, where a moved channel
had to be filled from outside the frame, is truly lost.
"""

import numpy as np

from unfilter.geometry import edge_strip, shift_channel
from unfilter.synth.base import FilterResult, finish

MAX_SHIFT = 8.0  # px, per axis
LOSSY = False  # only an edge strip is lost


def sample_params(rng: np.random.Generator) -> dict:
    def shift() -> list[float]:
        return [round(float(v), 2) for v in rng.uniform(-MAX_SHIFT, MAX_SHIFT, 2)]

    return {"shift_r": shift(), "shift_b": shift()}


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    out = img.astype(np.float32, copy=True)
    lost = np.zeros(img.shape[:2], dtype=bool)
    for channel, key in ((0, "shift_r"), (2, "shift_b")):
        dx, dy = params[key]
        out[..., channel] = shift_channel(img[..., channel], dx, dy)  # edge extended, marked lost
        lost |= edge_strip(img.shape[:2], dx, dy)
    return FilterResult(finish(out), params, lost)
