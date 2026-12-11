"""invert: photo-negative (1 - x), on the whole image or one box. Undo = invert again."""

import numpy as np

from unfilter.synth.base import FilterResult, box_slices, finish, no_loss, sample_box

LOSSY = False


def sample_params(rng: np.random.Generator) -> dict:
    return {"box": None if rng.random() < 0.5 else sample_box(rng, 0.2, 0.6)}


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    rows, cols = box_slices(params["box"], img.shape)
    out = img.astype(np.float32, copy=True)
    out[rows, cols] = 1.0 - out[rows, cols]
    return FilterResult(finish(out), params, no_loss(img))
