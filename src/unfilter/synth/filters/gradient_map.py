"""gradient_map: replace every pixel by a colour ramp looked up by its luma (duotone/tritone).

The yellow-black poster look of sample 1. All original colour is gone (only the luma survives,
through the ramp), so the whole image is lost_mask.
"""

import numpy as np

from unfilter.synth.base import FilterResult, finish
from unfilter.synth.color import lum

LOSSY = True


def sample_params(rng: np.random.Generator) -> dict:
    stops = int(rng.integers(2, 4))  # 2 = duotone, 3 = tritone
    colors = [[round(float(c), 3) for c in rng.uniform(0, 1, 3)] for _ in range(stops)]
    colors.sort(key=lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])  # dark -> light
    middle = [round(float(rng.uniform(0.3, 0.7)), 3)] if stops == 3 else []
    return {"colors": colors, "positions": [0.0, *middle, 1.0]}


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    y = lum(img)
    positions = np.asarray(params["positions"], dtype=np.float32)
    colors = np.asarray(params["colors"], dtype=np.float32)
    # Piecewise-linear lookup: each channel of the ramp interpolated at the pixel's luma.
    out = np.stack([np.interp(y, positions, colors[:, c]) for c in range(3)], axis=-1)
    return FilterResult(finish(out), params, np.ones(img.shape[:2], dtype=bool))
