"""Chains of synthetic filters.

`random_chain` applies 1-5 different random filters (benchmarks, training data);
`apply_chain` replays a list of steps exactly (the steps are plain JSON).

lost_mask of a chain = union (OR) of every step's mask. That is an approximation: when a later
step moves pixels (rgb_split, glitch_bars, chromatic_aberration) the earlier masks are not
moved with them.
"""

from dataclasses import dataclass

import numpy as np

from unfilter.synth.filters import FILTERS

MAX_STEPS = 5


@dataclass(frozen=True)
class ChainResult:
    img: np.ndarray  # float32 RGB [0, 1]
    steps: list[dict]  # [{"filter": name, "params": {...}}, ...] in the order applied
    lost_mask: np.ndarray  # bool (H, W)


def apply_chain(img: np.ndarray, steps: list[dict]) -> ChainResult:
    """Run the steps in order. Every step's params are complete, so no randomness is used."""
    unused = np.random.default_rng(0)
    out = img
    lost = np.zeros(img.shape[:2], dtype=bool)
    for step in steps:
        result = FILTERS[step["filter"]].apply(out, unused, **step["params"])
        out, lost = result.img, lost | result.lost_mask
    return ChainResult(out.astype(np.float32), [dict(step) for step in steps], lost)


def random_chain(
    img: np.ndarray,
    rng: np.random.Generator,
    n: int | None = None,
    pool: list[str] | None = None,
) -> ChainResult:
    """`n` (default 1-5, random) different filters from `pool` (default: all), random params."""
    names = sorted(pool or FILTERS)
    count = n if n is not None else int(rng.integers(1, MAX_STEPS + 1))
    chosen = rng.choice(names, size=min(count, len(names)), replace=False)
    steps = [{"filter": str(name), "params": FILTERS[name].sample_params(rng)} for name in chosen]
    return apply_chain(img, steps)
