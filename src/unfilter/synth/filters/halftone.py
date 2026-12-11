"""halftone: a rotated grid of round dots, multiplied over the picture (print / comic look).

Invertible in practice: the dots are periodic, so they sit on a few sharp peaks of the 2D
spectrum that an FFT notch can remove. Dots never go fully black here (strength <= 0.6).
"""

import numpy as np

from unfilter.synth.base import FilterResult, finish, no_loss

LOSSY = False


def sample_params(rng: np.random.Generator) -> dict:
    black = rng.random() < 0.7
    color = [0.0, 0.0, 0.0] if black else [round(float(c), 3) for c in rng.uniform(0, 1, 3)]
    return {
        "period": round(float(rng.uniform(4, 12)), 2),  # px between dot centres
        "angle": round(float(rng.uniform(0, 90)), 1),  # degrees; screens are often 15/45
        "dot": round(float(rng.uniform(0.25, 0.45)), 3),  # dot radius, fraction of period
        "strength": round(float(rng.uniform(0.2, 0.6)), 3),
        "color": color,
    }


def dot_mask(shape: tuple[int, int], period: float, angle: float, dot: float) -> np.ndarray:
    """1 inside a dot, 0 between dots, ~1 px soft edge."""
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32) + 0.5
    theta = np.deg2rad(angle)
    # Rotate the pixel grid, then measure in "cells": the fractional part of u / period
    # says where we are inside the current cell; the cell centre is at 0.5.
    u = (xx * np.cos(theta) + yy * np.sin(theta)) / period
    v = (-xx * np.sin(theta) + yy * np.cos(theta)) / period
    r = np.hypot(u % 1.0 - 0.5, v % 1.0 - 0.5)  # distance to the dot centre, in cells
    return np.clip((dot - r) * period + 0.5, 0.0, 1.0)


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    m = dot_mask(img.shape[:2], params["period"], params["angle"], params["dot"])[..., None]
    color = np.asarray(params["color"], dtype=np.float32)
    # Multiply blend of a dot layer at `strength`: out = img * (1 - s * m * (1 - color)).
    # White parts of the dot colour leave the picture untouched.
    out = img * (1.0 - params["strength"] * m * (1.0 - color))
    return FilterResult(finish(out), params, no_loss(img))
