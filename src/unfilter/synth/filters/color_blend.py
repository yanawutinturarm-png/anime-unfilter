"""color_blend: the "color" blend mode in a box, the tinted blocks of sample 2 (teal, beige...).

Inside the box every pixel takes the layer's hue and saturation but keeps its own luma
(W3C SetLum). Mixed at `opacity`, the original colour still weighs (1 - opacity), so it can be
read back while that weight is >= MIN_GAIN; above that the box's colour is lost.
"""

import numpy as np

from unfilter.synth.base import MIN_GAIN, FilterResult, box_slices, finish, sample_box
from unfilter.synth.color import lum, set_lum

LOSSY = True  # when nearly opaque


def sample_params(rng: np.random.Generator) -> dict:
    return {
        "color": [round(float(c), 3) for c in rng.uniform(0, 1, 3)],
        "opacity": round(float(rng.uniform(0.5, 1.0)), 3),
        "box": None if rng.random() < 0.2 else sample_box(rng, 0.2, 0.7),
    }


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    rows, cols = box_slices(params["box"], img.shape)
    out = img.astype(np.float32, copy=True)
    region = out[rows, cols]
    layer = np.broadcast_to(np.asarray(params["color"], dtype=np.float32), region.shape)
    tinted = set_lum(layer, lum(region))  # layer colour at the original brightness
    out[rows, cols] = region + params["opacity"] * (tinted - region)
    lost = np.zeros(img.shape[:2], dtype=bool)
    lost[rows, cols] = (1.0 - params["opacity"]) < MIN_GAIN
    return FilterResult(finish(out), params, lost)
