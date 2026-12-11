"""Small geometry helpers shared by synthetic filters and their inverses."""

import math

import numpy as np
from scipy import ndimage

SPLINE_ORDER = 5  # quintic: +2-3 dB over cubic on a shift round trip, about 2x slower


def edge_strip(shape: tuple[int, int], dx: float, dy: float) -> np.ndarray:
    """Pixels whose value came from outside the frame when content moves by (dx, dy) px
    (+x right, +y down), plus 1 px for the interpolation kernel."""
    lost = np.zeros(shape, dtype=bool)
    mx = math.ceil(abs(dx)) + 1 if dx else 0
    my = math.ceil(abs(dy)) + 1 if dy else 0
    if dx > 0:
        lost[:, :mx] = True  # content moved right: the left edge came from x < 0
    elif dx < 0:
        lost[:, -mx:] = True
    if dy > 0:
        lost[:my, :] = True
    elif dy < 0:
        lost[-my:, :] = True
    return lost


def shift_channel(channel: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Move one channel by (dx, dy) px (+x right, +y down); sub-pixel via a spline, edge extended.

    The same call does the synthetic split and its inverse, so whole-pixel shifts round-trip
    exactly. scipy takes (rows, cols) = (dy, dx).
    """
    return ndimage.shift(channel, (dy, dx), order=SPLINE_ORDER, mode="nearest")
