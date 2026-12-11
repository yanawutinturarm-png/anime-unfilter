"""sharpen: unsharp mask, out = img + amount * (img - blur(img, radius)).

Pushes edges apart (halos). Mostly undoable by mild deconvolution, except where the
overshoot ran past 0 or 1 and got clipped: those pixels are lost.
"""

import numpy as np
from scipy import ndimage

from unfilter.synth.base import FilterResult, finish

LOSSY = True  # where the overshoot clips


def sample_params(rng: np.random.Generator) -> dict:
    return {
        "amount": round(float(rng.uniform(0.5, 2.0)), 3),
        "radius": round(float(rng.uniform(0.8, 3.0)), 2),  # gaussian sigma, px
    }


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    sigma = params["radius"]
    blurred = ndimage.gaussian_filter(img, sigma=(sigma, sigma, 0), mode="nearest")
    raw = img + params["amount"] * (img - blurred)
    lost = ((raw < 0.0) | (raw > 1.0)).any(axis=-1)
    return FilterResult(finish(raw), params, lost)
