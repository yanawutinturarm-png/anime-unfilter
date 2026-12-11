"""grain: film-grain style gaussian noise, per channel (colour) or shared (monochrome).

Not lossy in the lost_mask sense: noise blurs every pixel a little instead of wiping some
out, and a denoiser estimates the original back. The noise comes from `noise_seed`, so the
params alone reproduce the exact output.
"""

import numpy as np

from unfilter.synth.base import FilterResult, finish, no_loss

LOSSY = False


def sample_params(rng: np.random.Generator) -> dict:
    return {
        "sigma": round(float(rng.uniform(0.01, 0.06)), 4),  # std of the noise, in 0..1 units
        "mono": bool(rng.random() < 0.5),
        "noise_seed": int(rng.integers(0, 2**31 - 1)),
    }


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    noise_rng = np.random.default_rng(params["noise_seed"])
    height, width = img.shape[:2]
    channels = 1 if params["mono"] else 3
    noise = noise_rng.normal(0.0, params["sigma"], (height, width, channels)).astype(np.float32)
    return FilterResult(finish(img + noise), params, no_loss(img))
