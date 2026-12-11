"""oversaturate: multiply HSV saturation by `factor` (the neon look of sample 3).

Invertible by dividing, except where saturation hit 100%: those colours were clipped and
their real saturation is unknown, so they are lost.
"""

import numpy as np

from unfilter.synth.base import FilterResult, finish
from unfilter.synth.color import hsv_to_rgb, rgb_to_hsv

LOSSY = True  # where saturation clips


def sample_params(rng: np.random.Generator) -> dict:
    return {"factor": round(float(rng.uniform(1.3, 2.5)), 3)}


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    hsv = rgb_to_hsv(img)
    boosted = hsv[..., 1] * params["factor"]
    lost = boosted > 1.0
    hsv[..., 1] = np.minimum(boosted, 1.0)
    return FilterResult(finish(hsv_to_rgb(hsv)), params, lost)
