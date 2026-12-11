"""What every synthetic filter returns, plus small helpers they share."""

from dataclasses import dataclass

import numpy as np

# 8-bit output keeps ~1/255 steps. Where the filter squeezes the original's changes below this
# gain (d output / d input), the original can no longer be read back: that pixel is "lost".
MIN_GAIN = 0.15


@dataclass(frozen=True)
class FilterResult:
    img: np.ndarray  # float32 RGB [0, 1], same shape as the input
    params: dict  # exactly what was used (JSON-safe); apply(img, rng, **params) repeats it
    lost_mask: np.ndarray  # bool (H, W): True where the original cannot be recovered


def no_loss(img: np.ndarray) -> np.ndarray:
    return np.zeros(img.shape[:2], dtype=bool)


def finish(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def sample_box(rng: np.random.Generator, low: float, high: float) -> list[float]:
    """Random axis-aligned box as fractions [x0, y0, x1, y1]; each side low..high of the image."""
    w, h = rng.uniform(low, high, 2)
    x0, y0 = rng.uniform(0, 1 - w), rng.uniform(0, 1 - h)
    return [round(float(v), 3) for v in (x0, y0, x0 + w, y0 + h)]


def box_slices(box: list[float] | None, shape: tuple[int, ...]) -> tuple[slice, slice]:
    """Fractional box -> (rows, cols) slices; None = the whole image."""
    height, width = shape[:2]
    if box is None:
        return slice(0, height), slice(0, width)
    x0, y0, x1, y1 = box
    cols = slice(round(x0 * width), max(round(x1 * width), round(x0 * width) + 1))
    rows = slice(round(y0 * height), max(round(y1 * height), round(y0 * height) + 1))
    return rows, cols
