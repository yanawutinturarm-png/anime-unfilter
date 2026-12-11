"""am_halftone: a colour screen whose dots grow with the ink each channel needs.

Amplitude-modulated (AM) halftone, like Photoshop's Color Halftone or a printed comic: every
channel is printed as ink on paper, and the ink covers 1 - value of each screen cell. So a
cell averages back to the value, but detail finer than the cell is gone (LOSSY): only a
low-pass of the picture survives. Unlike `halftone` (a fixed dot layer multiplied on top),
the dots here change size with the picture, so dividing by one pattern cannot undo them.

The dot shape is the classic "Euclidean" spot function cos(2 pi u) + cos(2 pi v): round dots
in light areas, a checkerboard at 50%, white holes in dark areas. `aspect` stretches the
screen along y (the picture was resized after screening), which makes the square lattice
oblique, as in sample 3. `region` limits the screen to a box (None = everywhere).
"""

import numpy as np

from unfilter.synth.base import FilterResult, finish, sample_box

LOSSY = True


def sample_params(rng: np.random.Generator) -> dict:
    stretched = rng.random() < 0.5
    local = rng.random() < 0.5
    return {
        "period": round(float(rng.uniform(4, 12)), 2),  # px between dot centres
        "angle": round(float(rng.uniform(0, 90)), 1),
        "aspect": round(float(rng.uniform(1.1, 1.5)), 3) if stretched else 1.0,
        "opacity": round(float(rng.uniform(0.6, 1.0)), 3),
        "region": sample_box(rng, 0.4, 0.9) if local else None,
    }


def _thresholds() -> tuple[np.ndarray, np.ndarray]:
    """Spot-function level that a given ink coverage needs: the area where spot >= level
    must be `coverage` of the cell. Read off a fine sampling of one cell."""
    t = (np.arange(512) + 0.5) / 512
    spot = (np.cos(2 * np.pi * t)[:, None] + np.cos(2 * np.pi * t)[None, :]).ravel()
    coverage = np.linspace(0.0, 1.0, 1025)
    return coverage, np.quantile(spot, 1.0 - coverage)


COVERAGE, LEVEL = _thresholds()


def spot(shape: tuple[int, int], period: float, angle: float, aspect: float) -> np.ndarray:
    """The spot function at each pixel centre, on the (stretched) rotated screen."""
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64) + 0.5
    yy = yy / aspect  # the screen was laid down before the picture was stretched in y
    theta = np.deg2rad(angle)
    u = (xx * np.cos(theta) + yy * np.sin(theta)) / period
    v = (-xx * np.sin(theta) + yy * np.cos(theta)) / period
    return np.cos(2 * np.pi * u) + np.cos(2 * np.pi * v)


def region_weight(shape: tuple[int, int], box, ramp: float) -> np.ndarray:
    """1 inside the fractional box, 0 beyond ramp/2 px outside it, linear in between."""
    height, width = shape
    if box is None:
        return np.ones(shape)
    x0, y0, x1, y1 = box[0] * width, box[1] * height, box[2] * width, box[3] * height
    yy, xx = np.mgrid[0:height, 0:width] + 0.5
    inside = np.minimum(np.minimum(xx - x0, x1 - xx), np.minimum(yy - y0, y1 - yy))
    return np.clip(inside / ramp + 0.5, 0.0, 1.0)


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    period = params["period"]
    s = spot(img.shape[:2], period, params["angle"], params["aspect"])
    edge = 4.0 / period  # spot change over ~1 px: a soft, anti-aliased dot edge
    screened = np.empty_like(img, dtype=np.float32)
    for c in range(3):
        coverage = 1.0 - np.clip(img[..., c], 0.0, 1.0)  # ink this channel needs
        level = np.interp(coverage, COVERAGE, LEVEL)
        ink = np.clip(0.5 + (s - level) / edge, 0.0, 1.0)
        ink = np.where(coverage <= 0.0, 0.0, np.where(coverage >= 1.0, 1.0, ink))
        screened[..., c] = 1.0 - ink
    weight = params["opacity"] * region_weight(img.shape[:2], params["region"], period)
    out = img * (1.0 - weight[..., None]) + screened * weight[..., None]
    return FilterResult(finish(out), params, weight > 0.5)
