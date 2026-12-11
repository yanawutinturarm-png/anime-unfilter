"""glitch_bars: horizontal bands slid sideways (digital glitch, like sample 1's bars).

Each bar: rows y..y+height moved by `shift` px, all channels or just one (colour fringes).
The strip the band leaves behind is filled by:
  wrap  - the part that slid out comes back on the other side (nothing lost),
  smear - the band's edge pixel repeated,
  black - zeros.
Smear / black strips hold no original content: lost. Undo = shift each band back.
"""

import numpy as np

from unfilter.synth.base import FilterResult, finish

LOSSY = True  # smear / black fills
CHANNELS = {"all": [0, 1, 2], "r": [0], "g": [1], "b": [2]}


def sample_params(rng: np.random.Generator) -> dict:
    bars = []
    for _ in range(int(rng.integers(3, 13))):
        magnitude = int(rng.integers(4, 81))
        bars.append(
            {
                "y": round(float(rng.uniform(0, 1)), 3),  # top of the bar, fraction of height
                "height": int(rng.integers(4, 61)),  # px
                "shift": magnitude if rng.random() < 0.5 else -magnitude,  # px, + = right
                "channel": "all" if rng.random() < 0.6 else str(rng.choice(["r", "g", "b"])),
                "fill": str(rng.choice(["wrap", "smear", "black"], p=[0.4, 0.4, 0.2])),
            }
        )
    return {"bars": bars}


def _slide(band: np.ndarray, shift: int, fill: str) -> np.ndarray:
    if fill == "wrap":
        return np.roll(band, shift, axis=1)
    out = np.empty_like(band)
    if shift > 0:
        out[:, shift:] = band[:, :-shift]
        out[:, :shift] = band[:, :1] if fill == "smear" else 0.0
    else:
        out[:, :shift] = band[:, -shift:]
        out[:, shift:] = band[:, -1:] if fill == "smear" else 0.0
    return out


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    height, width = img.shape[:2]
    out = img.astype(np.float32, copy=True)
    lost = np.zeros((height, width), dtype=bool)
    for bar in params["bars"]:
        top = min(int(bar["y"] * height), height - 1)
        rows = slice(top, min(top + bar["height"], height))
        shift = int(np.clip(bar["shift"], -(width - 1), width - 1))
        if shift == 0:
            continue
        channels = CHANNELS[bar["channel"]]
        out[rows, :, channels] = _slide(out[rows][:, :, channels], shift, bar["fill"])
        if bar["fill"] != "wrap":
            strip = slice(0, shift) if shift > 0 else slice(width + shift, width)
            lost[rows, strip] = True
    return FilterResult(finish(out), params, lost)
