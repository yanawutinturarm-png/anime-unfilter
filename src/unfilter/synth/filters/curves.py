"""curves: per-channel levels (black / white point) and gamma, like Levels in an editor.

out = clip((x - black) / (white - black), 0, 1) ** gamma
Invertible where nothing was clipped and the curve is not too flat. Its slope is
d out / d x = gamma * t ** (gamma - 1) / (white - black) with t the levelled value; below
MIN_GAIN (or clipped) the original can no longer be read back.
"""

import numpy as np

from unfilter.synth.base import MIN_GAIN, FilterResult, finish

LOSSY = True  # where levels clip


def sample_params(rng: np.random.Generator) -> dict:
    def three(low: float, high: float) -> list[float]:
        return [round(float(v), 3) for v in rng.uniform(low, high, 3)]

    return {"black": three(0.0, 0.12), "white": three(0.88, 1.0), "gamma": three(0.6, 1.6)}


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    black = np.asarray(params["black"], dtype=np.float32)
    white = np.asarray(params["white"], dtype=np.float32)
    gamma = np.asarray(params["gamma"], dtype=np.float32)
    span = white - black
    raw = (img - black) / span
    t = np.clip(raw, 0.0, 1.0)
    slope = gamma * np.power(np.maximum(t, 1e-6), gamma - 1) / span
    clipped = (raw < 0) | (raw > 1)
    lost = (clipped | (slope < MIN_GAIN)).any(axis=-1)
    return FilterResult(finish(t**gamma), params, lost)
