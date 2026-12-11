"""posterize: few flat tones. "levels" rounds each channel to `levels` steps; "threshold"
turns the luma into pure black / white.

Everything between the steps is gone (smooth shading, line detail), so the whole image is
lost_mask: dequantising can only guess.
"""

import numpy as np

from unfilter.synth.base import FilterResult, finish
from unfilter.synth.color import lum

LOSSY = True


def sample_params(rng: np.random.Generator) -> dict:
    return {
        "mode": "threshold" if rng.random() < 0.25 else "levels",
        "levels": int(rng.integers(2, 7)),  # 2..6 steps per channel
        "threshold": round(float(rng.uniform(0.3, 0.7)), 3),
    }


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    if params["mode"] == "threshold":
        out = np.repeat((lum(img) >= params["threshold"])[..., None], 3, axis=-1)
    else:
        steps = params["levels"] - 1
        out = np.round(img * steps) / steps
    return FilterResult(finish(out), params, np.ones(img.shape[:2], dtype=bool))
