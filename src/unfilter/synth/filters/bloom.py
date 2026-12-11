"""bloom: glow around highlights. Pixels brighter than `threshold` (luma) are blurred by
`sigma` and added back at `intensity`.

The glow layer can be estimated and subtracted, except where the sum clipped at 1:
those pixels are lost.
"""

import numpy as np
from scipy import ndimage

from unfilter.synth.base import FilterResult, finish
from unfilter.synth.color import lum

LOSSY = True  # where the glow clips


def sample_params(rng: np.random.Generator) -> dict:
    return {
        "threshold": round(float(rng.uniform(0.55, 0.85)), 3),
        "sigma": round(float(rng.uniform(4.0, 20.0)), 2),
        "intensity": round(float(rng.uniform(0.4, 1.5)), 3),
    }


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    t = params["threshold"]
    # How far above the threshold each pixel is, 0..1: only those feed the glow.
    weight = np.clip((lum(img) - t) / (1.0 - t), 0.0, 1.0)[..., None]
    sigma = params["sigma"]
    glow = ndimage.gaussian_filter(img * weight, sigma=(sigma, sigma, 0), mode="nearest")
    raw = img + params["intensity"] * glow
    return FilterResult(finish(raw), params, (raw > 1.0).any(axis=-1))
