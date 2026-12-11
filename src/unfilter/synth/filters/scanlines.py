"""scanlines: every `period`-th row (and the `thickness`-1 rows under it) gets darker.

Invertible: the rows keep at least half their brightness, so dividing by the same factor
brings them back; a detector finds the period as peaks on the vertical axis of the spectrum.
"""

import numpy as np

from unfilter.synth.base import FilterResult, finish, no_loss

LOSSY = False


def sample_params(rng: np.random.Generator) -> dict:
    period = int(rng.integers(2, 7))  # 2..6 px
    return {
        "period": period,
        "thickness": int(rng.integers(1, min(2, period - 1) + 1)),
        "strength": round(float(rng.uniform(0.1, 0.5)), 3),
        "offset": int(rng.integers(0, period)),
    }


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    rows = np.arange(img.shape[0])
    on_line = (rows - params["offset"]) % params["period"] < params["thickness"]
    gain = np.where(on_line, 1.0 - params["strength"], 1.0).astype(np.float32)
    return FilterResult(finish(img * gain[:, None, None]), params, no_loss(img))
