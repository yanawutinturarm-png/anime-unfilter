"""chromatic_aberration: red and blue scaled about the image centre (lens-like radial fringes).

A scale s moves a point at distance r from the centre to s * r, so fringes grow towards the
edges. Invertible by scaling back; only the edge, where a shrunk channel had to be filled
from outside the frame, is lost.
"""

import numpy as np
from scipy import ndimage

from unfilter.synth.base import FilterResult, finish

LOSSY = False  # edge only


def sample_params(rng: np.random.Generator) -> dict:
    return {
        "scale_r": round(float(rng.uniform(0.985, 1.015)), 4),
        "scale_b": round(float(rng.uniform(0.985, 1.015)), 4),
    }


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    height, width = img.shape[:2]
    cy, cx = (height - 1) / 2, (width - 1) / 2
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    out = img.astype(np.float32, copy=True)
    lost = np.zeros((height, width), dtype=bool)
    for channel, key in ((0, "scale_r"), (2, "scale_b")):
        s = params[key]
        if s == 1.0:
            continue
        # Each output pixel reads the input at centre + (p - centre) / s.
        src_y, src_x = cy + (yy - cy) / s, cx + (xx - cx) / s
        out[..., channel] = ndimage.map_coordinates(
            img[..., channel], [src_y, src_x], order=3, mode="nearest"
        )
        lost |= (src_y < 0) | (src_y > height - 1) | (src_x < 0) | (src_x > width - 1)
    return FilterResult(finish(out), params, lost)
