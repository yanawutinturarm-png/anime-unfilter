"""Colour helpers for the synthetic filters (vectorised; float32 RGB in [0, 1], any shape (..., 3)).

HSV: hue h in [0, 1) (one turn), saturation s, value v = max channel.
set_lum / clip_color: the W3C compositing formulas behind the "color" blend mode.
"""

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)  # Rec. 709 weights


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    v = rgb.max(axis=-1)
    delta = v - rgb.min(axis=-1)
    safe = np.where(delta > 0, delta, 1.0)  # avoid 0/0 on grays; their hue is set to 0 below
    # Hue = which sixth of the colour wheel, from which channel is the largest.
    h = np.where(
        v == r, ((g - b) / safe) % 6, np.where(v == g, (b - r) / safe + 2, (r - g) / safe + 4)
    )
    h = np.where(delta > 0, h / 6.0, 0.0)
    s = np.where(v > 0, delta / np.where(v > 0, v, 1.0), 0.0)
    return np.stack([h, s, v], axis=-1).astype(np.float32)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[..., 0] % 1.0, hsv[..., 1], hsv[..., 2]
    sector = np.floor(h * 6.0)
    f = h * 6.0 - sector  # position inside the sector
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    sector = sector.astype(int) % 6
    choices = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    out = [np.select([sector == i for i in range(6)], [c[k] for c in choices]) for k in range(3)]
    return np.stack(out, axis=-1).astype(np.float32)


def lum(rgb: np.ndarray) -> np.ndarray:
    return rgb @ LUMA


def clip_color(rgb: np.ndarray) -> np.ndarray:
    """Pull an out-of-gamut colour back into [0, 1] along the line to its own gray: same luma."""
    y = lum(rgb)[..., None]  # the gray with the same luma
    low, high = rgb.min(axis=-1, keepdims=True), rgb.max(axis=-1, keepdims=True)
    below = low < 0
    rgb = np.where(below, y + (rgb - y) * y / np.where(below, y - low, 1.0), rgb)
    above = high > 1
    rgb = np.where(above, y + (rgb - y) * (1 - y) / np.where(above, high - y, 1.0), rgb)
    return rgb.astype(np.float32)


def set_lum(rgb: np.ndarray, target: np.ndarray) -> np.ndarray:
    """`rgb`'s hue and saturation with luma `target`."""
    return clip_color(rgb + (target - lum(rgb))[..., None])
