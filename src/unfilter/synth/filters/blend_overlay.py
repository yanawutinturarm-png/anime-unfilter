"""blend_overlay: a solid colour layer blended over the image (or a box) like in an editor.

a = original pixel, b = layer colour, both 0..1; result = a + opacity * (blend(a, b) - a).
Invertible where the result still changes enough when `a` changes. That rate is
gain = (1 - opacity) + opacity * d blend / d a; below MIN_GAIN, 8-bit output cannot tell the
original values apart any more, so those pixels go into lost_mask (opaque paint, near-black
multiply, ...).
"""

import numpy as np

from unfilter.synth.base import MIN_GAIN, FilterResult, box_slices, finish, sample_box

LOSSY = True  # sometimes: depends on mode, colour and opacity
MODES = ("multiply", "screen", "overlay", "soft_light", "normal")


def sample_params(rng: np.random.Generator) -> dict:
    return {
        "mode": str(rng.choice(MODES)),
        "color": [round(float(c), 3) for c in rng.uniform(0, 1, 3)],
        # Up to fully opaque: real edits paint solid blocks too (sample 2's beige block).
        "opacity": round(float(rng.uniform(0.3, 1.0)), 3),
        "box": None if rng.random() < 0.3 else sample_box(rng, 0.2, 0.7),
    }


def blend(mode: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if mode == "multiply":
        return a * b
    if mode == "screen":  # multiply the inverses: always lightens
        return 1 - (1 - a) * (1 - b)
    if mode == "overlay":  # multiply in the shadows, screen in the highlights
        return np.where(a < 0.5, 2 * a * b, 1 - 2 * (1 - a) * (1 - b))
    if mode == "soft_light":  # "Pegtop" soft light: smooth, no kink at a = 0.5
        return (1 - 2 * b) * a**2 + 2 * b * a
    if mode == "normal":
        return np.broadcast_to(b, a.shape)
    raise ValueError(f"unknown blend mode {mode!r}")


def blend_slope(mode: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """d blend / d a: how strongly the original still shows through the blend."""
    if mode == "multiply":
        return np.broadcast_to(b, a.shape)
    if mode == "screen":
        return np.broadcast_to(1 - b, a.shape)
    if mode == "overlay":
        return np.where(a < 0.5, 2 * b, 2 * (1 - b))
    if mode == "soft_light":
        return 2 * (1 - 2 * b) * a + 2 * b
    if mode == "normal":
        return np.zeros_like(a)
    raise ValueError(f"unknown blend mode {mode!r}")


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    mode, opacity = params["mode"], params["opacity"]
    color = np.asarray(params["color"], dtype=np.float32)
    rows, cols = box_slices(params["box"], img.shape)
    out = img.astype(np.float32, copy=True)
    region = out[rows, cols]
    out[rows, cols] = region + opacity * (blend(mode, region, color) - region)
    gain = (1 - opacity) + opacity * blend_slope(mode, region, color)
    lost = np.zeros(img.shape[:2], dtype=bool)
    lost[rows, cols] = (gain < MIN_GAIN).any(axis=-1)
    return FilterResult(finish(out), params, lost)
