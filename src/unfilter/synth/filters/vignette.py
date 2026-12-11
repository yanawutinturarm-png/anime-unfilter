"""vignette: darken towards the corners: gain = 1 - strength * r ** power.

r is the distance to the (possibly off-centre) centre, divided by the distance to the
farthest corner, so r = 1 there. The gain never drops below 1 - 0.7 = 0.3, so dividing by it
restores the picture: not lossy.
"""

import numpy as np

from unfilter.synth.base import FilterResult, finish, no_loss

LOSSY = False


def sample_params(rng: np.random.Generator) -> dict:
    return {
        "strength": round(float(rng.uniform(0.2, 0.7)), 3),
        "power": round(float(rng.uniform(1.5, 3.0)), 2),
        "center": [round(float(v), 3) for v in rng.uniform(0.4, 0.6, 2)],  # x, y fractions
    }


def gain_map(shape: tuple[int, int], strength: float, power: float, center: list[float]):
    height, width = shape
    cx, cy = center[0] * (width - 1), center[1] * (height - 1)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    corners = [(0, 0), (0, width - 1), (height - 1, 0), (height - 1, width - 1)]
    farthest = max(np.hypot(y - cy, x - cx) for y, x in corners)
    r = np.hypot(yy - cy, xx - cx) / farthest
    return (1.0 - strength * r**power).astype(np.float32)


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    gain = gain_map(img.shape[:2], params["strength"], params["power"], params["center"])
    return FilterResult(finish(img * gain[..., None]), params, no_loss(img))
