"""grunge_texture: dirty blotches and cracks multiplied over the picture (sample 1's grit).

The texture is procedural (made from `texture_seed`, no borrowed images):
  blotches - "value noise": random grids at a few sizes, smoothly enlarged and summed; the
             top `coverage` share becomes grime,
  cracks   - thin random zig-zag lines at full darkness.
Blended like multiply with `color`; where the original keeps < MIN_GAIN of its weight it is
lost (black cracks at full strength).
"""

import numpy as np
from PIL import Image, ImageDraw

from unfilter.synth.base import MIN_GAIN, FilterResult, finish

LOSSY = True
SHAPE_KEYS = ("texture_seed", "scale", "coverage", "cracks")  # what texture() needs


def sample_params(rng: np.random.Generator) -> dict:
    return {
        "texture_seed": int(rng.integers(0, 2**31 - 1)),
        "scale": round(float(rng.uniform(8, 64)), 1),  # blotch size, px
        "coverage": round(float(rng.uniform(0.2, 0.6)), 3),
        "cracks": int(rng.integers(0, 9)),
        "strength": round(float(rng.uniform(0.5, 1.0)), 3),
        "color": [round(float(c), 3) for c in rng.uniform(0, 0.4, 3)],  # dark grime
    }


def _value_noise(rng, shape, scale) -> np.ndarray:
    height, width = shape
    total = np.zeros(shape, dtype=np.float32)
    for octave in range(3):  # each octave: half the size, half the weight
        cell = max(scale / 2**octave, 2.0)
        grid = rng.random((int(height / cell) + 2, int(width / cell) + 2)).astype(np.float32)
        big = Image.fromarray(grid).resize(
            (round(grid.shape[1] * cell), round(grid.shape[0] * cell)), Image.Resampling.BICUBIC
        )
        total += np.asarray(big, dtype=np.float32)[:height, :width] * 0.5**octave
    return total


def texture(shape, texture_seed: int, scale: float, coverage: float, cracks: int) -> np.ndarray:
    """0..1 grime amount per pixel."""
    rng = np.random.default_rng(texture_seed)
    noise = _value_noise(rng, shape, scale)
    cut = np.quantile(noise, 1 - coverage)  # the top `coverage` share is grime
    blotches = np.clip((noise - cut) / (noise.std() * 0.5 + 1e-6), 0, 1) * 0.7
    height, width = shape
    lines = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(lines)
    for _ in range(cracks):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        points = [(x, y)]
        for _ in range(int(rng.integers(4, 12))):
            x += rng.normal(0, width / 12)
            y += rng.normal(0, height / 12)
            points.append((x, y))
        draw.line(points, fill=255, width=int(rng.integers(1, 4)))
    return np.maximum(blotches, np.asarray(lines, dtype=np.float32) / 255.0)


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    t = texture(img.shape[:2], **{k: params[k] for k in SHAPE_KEYS})[..., None]
    color = np.asarray(params["color"], dtype=np.float32)
    gain = 1.0 - params["strength"] * t * (1.0 - color)  # multiply blend at `strength`
    lost = (gain < MIN_GAIN).any(axis=-1)
    return FilterResult(finish(img * gain), params, lost)
