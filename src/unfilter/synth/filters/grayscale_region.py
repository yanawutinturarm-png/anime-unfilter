"""grayscale_region: one box loses its colour, keeping only brightness (Rec. 709 luma).

Lossy: the box keeps its luma, but its colour is gone and can only be painted back from
neighbouring blocks or a reference (color transfer / colorization), so the box is lost_mask.
"""

import numpy as np

from unfilter.synth.base import FilterResult, box_slices, finish, sample_box

LOSSY = True
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def sample_params(rng: np.random.Generator) -> dict:
    return {"box": sample_box(rng, 0.2, 0.6)}


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    rows, cols = box_slices(params["box"], img.shape)
    out = img.astype(np.float32, copy=True)
    out[rows, cols] = (out[rows, cols] @ LUMA)[..., None]  # same value in R, G and B
    lost = np.zeros(img.shape[:2], dtype=bool)
    lost[rows, cols] = True
    return FilterResult(finish(out), params, lost)
