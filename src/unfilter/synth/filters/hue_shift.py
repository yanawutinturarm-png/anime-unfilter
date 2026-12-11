"""hue_shift: turn every colour around the colour wheel by `degrees` (HSV hue rotation).

Invertible: saturation and value are untouched, so turning back restores the picture.
"""

import numpy as np

from unfilter.synth.base import FilterResult, finish, no_loss
from unfilter.synth.color import hsv_to_rgb, rgb_to_hsv

LOSSY = False


def sample_params(rng: np.random.Generator) -> dict:
    return {"degrees": round(float(rng.uniform(-180, 180)), 1)}


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    hsv = rgb_to_hsv(img)
    hsv[..., 0] = (hsv[..., 0] + params["degrees"] / 360.0) % 1.0
    return FilterResult(finish(hsv_to_rgb(hsv)), params, no_loss(img))
