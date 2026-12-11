"""Presets that mimic the sample images: `eva_blocks`, `cyber_glitch`, `neon_halftone`.

Each one draws its own params from `rng` inside ranges picked to look like the matching
sample (docs/taxonomy.md, docs/PLAN.md section 4) and returns a ChainResult, so the steps
replay with apply_chain like any other chain.
"""

from collections.abc import Callable
from itertools import pairwise

import numpy as np

from unfilter.synth.chain import ChainResult, apply_chain
from unfilter.synth.filters import glitch_bars, text_overlay

# Colours seen in sample 2's blocks.
EVA_TINTS = {
    "maroon": [0.45, 0.10, 0.13],
    "red": [0.85, 0.12, 0.08],
    "teal": [0.10, 0.78, 0.75],
    "beige": [0.96, 0.82, 0.62],
}
YELLOW = [0.98, 0.90, 0.08]


def _r(rng: np.random.Generator, low: float, high: float, digits: int = 3) -> float:
    return round(float(rng.uniform(low, high)), digits)


def _grid_cells(rng: np.random.Generator) -> list[list[float]]:
    """Cut the image by 1-2 vertical and 1-2 horizontal lines; return every cell as a box."""
    xs = [0.0, *sorted(_r(rng, 0.2, 0.8) for _ in range(int(rng.integers(1, 3)))), 1.0]
    ys = [0.0, *sorted(_r(rng, 0.2, 0.8) for _ in range(int(rng.integers(1, 3)))), 1.0]
    return [[x0, y0, x1, y1] for y0, y1 in pairwise(ys) for x0, x1 in pairwise(xs)]


def eva_blocks(img: np.ndarray, rng: np.random.Generator) -> ChainResult:
    """3-6 cells of a random grid, each grayscale / multiply / overlay / colour tint, + grain,
    saved as JPEG like a Pinterest upload.

    Tuned against sample 2 (2026-10-21): at least one gray block, gray blocks lightened with
    a gray screen (the sample's gray face is bright), multiply kept light (<= 0.7), final JPEG.
    """
    cells = _grid_cells(rng)
    count = int(rng.integers(3, min(6, len(cells)) + 1))
    picked = rng.choice(len(cells), size=count, replace=False)
    # One gray block is forced; more gray made ~45% of the picture gray (sample 2: ~24%).
    kinds, weights = ["grayscale", "multiply", "overlay", "color"], [0.15, 0.3, 0.25, 0.3]
    steps = []
    for number, index in enumerate(picked):
        box = cells[index]
        kind = "grayscale" if number == 0 else str(rng.choice(kinds, p=weights))
        if kind == "grayscale":
            lighten = {"mode": "screen", "color": [0.55] * 3, "opacity": _r(rng, 0.5, 0.85)}
            steps.append({"filter": "grayscale_region", "params": {"box": box}})
            steps.append({"filter": "blend_overlay", "params": lighten | {"box": box}})
        elif kind == "color":
            tint = EVA_TINTS[str(rng.choice(["teal", "beige"]))]
            params = {"color": tint, "opacity": _r(rng, 0.7, 1.0), "box": box}
            steps.append({"filter": "color_blend", "params": params})
        else:
            tint = EVA_TINTS[str(rng.choice(["maroon", "red"]))]
            opacity = _r(rng, 0.4, 0.7) if kind == "multiply" else _r(rng, 0.5, 0.85)
            params = {"mode": kind, "color": tint, "opacity": opacity, "box": box}
            steps.append({"filter": "blend_overlay", "params": params})
    seed = int(rng.integers(0, 2**31 - 1))
    grain = {"sigma": _r(rng, 0.02, 0.04, 4), "mono": False, "noise_seed": seed}
    steps.append({"filter": "grain", "params": grain})
    steps.append({"filter": "jpeg", "params": {"quality": int(rng.integers(60, 86))}})
    return apply_chain(img, steps)


def cyber_glitch(img: np.ndarray, rng: np.random.Generator) -> ChainResult:
    """posterize -> yellow-black gradient map -> glitch bars + RGB split -> grunge.

    Tuned against sample 1 (2026-10-21): the ramp stays black up to 30-45% luma (the sample is
    ~55% solid black), and the grunge is mostly thin cracks with few small blotches (big
    blotches looked like camouflage).
    """
    bars = glitch_bars.sample_params(rng)["bars"]
    black_until = _r(rng, 0.3, 0.45)
    steps = [
        {
            "filter": "posterize",
            "params": {"mode": "levels", "levels": int(rng.integers(3, 5)), "threshold": 0.5},
        },
        {
            "filter": "gradient_map",
            "params": {
                "colors": [[0.03, 0.03, 0.03], [0.03, 0.03, 0.03], YELLOW, [1.0, 1.0, 0.95]],
                "positions": [0.0, black_until, _r(rng, black_until + 0.2, 0.8), 1.0],
            },
        },
        {"filter": "glitch_bars", "params": {"bars": bars}},
        {
            "filter": "rgb_split",
            "params": {
                "shift_r": [_r(rng, 2, 6, 2), _r(rng, -1, 1, 2)],
                "shift_b": [_r(rng, -6, -2, 2), _r(rng, -1, 1, 2)],
            },
        },
        {
            "filter": "grunge_texture",
            "params": {
                "texture_seed": int(rng.integers(0, 2**31 - 1)),
                "scale": _r(rng, 8, 20, 1),
                "coverage": _r(rng, 0.03, 0.1),
                "cracks": int(rng.integers(6, 15)),
                "strength": _r(rng, 0.85, 1.0),
                "color": [0.0, 0.0, 0.0],
            },
        },
    ]
    return apply_chain(img, steps)


def neon_halftone(img: np.ndarray, rng: np.random.Generator) -> ChainResult:
    """brighten -> oversaturate -> text -> halftone -> scanlines -> RGB split -> noise.

    Tuned against sample 3 (2026-10-21): a curves step lifts everything first (the sample is
    washed-out bright, ~5% dark pixels), saturation a bit lower, and a big RGB split (the
    sample shows a wide ghosted double image).
    """
    white = _r(rng, 0.6, 0.75)  # same white point for all channels: brighten without a tint
    gamma = _r(rng, 0.6, 0.8)
    steps = [
        {
            "filter": "curves",
            "params": {"black": [0.0] * 3, "white": [white] * 3, "gamma": [gamma] * 3},
        },
        {"filter": "oversaturate", "params": {"factor": _r(rng, 1.8, 2.3)}},
        {
            "filter": "text_overlay",
            "params": {
                "text": str(rng.choice(text_overlay.WORDS)),
                "font": "impact",
                "size": _r(rng, 0.25, 0.35),
                "center": [_r(rng, 0.4, 0.6), _r(rng, 0.4, 0.6)],
                "angle": _r(rng, -4, 4, 1),
                "color": YELLOW,
                "opacity": _r(rng, 0.9, 1.0),
            },
        },
        {
            "filter": "halftone",
            "params": {
                "period": _r(rng, 5, 8, 2),
                "angle": _r(rng, 0, 90, 1),
                "dot": _r(rng, 0.3, 0.4),
                "strength": _r(rng, 0.2, 0.35),  # brightened picture shows dots more
                "color": [0.0, 0.0, 0.0],
            },
        },
        {
            "filter": "scanlines",
            "params": {
                "period": int(rng.integers(3, 6)),
                "thickness": 1,
                "strength": _r(rng, 0.15, 0.35),
                "offset": 0,
            },
        },
        {
            "filter": "rgb_split",
            "params": {
                "shift_r": [_r(rng, 10, 18, 2), _r(rng, -3, 3, 2)],
                "shift_b": [_r(rng, -18, -10, 2), _r(rng, -3, 3, 2)],
            },
        },
        {
            "filter": "grain",
            "params": {
                "sigma": _r(rng, 0.02, 0.04, 4),
                "mono": False,
                "noise_seed": int(rng.integers(0, 2**31 - 1)),
            },
        },
    ]
    return apply_chain(img, steps)


PRESETS: dict[str, Callable[[np.ndarray, np.random.Generator], ChainResult]] = {
    "eva_blocks": eva_blocks,
    "cyber_glitch": cyber_glitch,
    "neon_halftone": neon_halftone,
}
