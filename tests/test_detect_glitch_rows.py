"""detect/glitch_rows: bands of rows slid sideways, found from the jumps at their edges."""

import json

import numpy as np
import pytest

from unfilter.detect import glitch_rows
from unfilter.synth.filters import glitch_bars
from unfilter.synth.samples import anime_test_image

SIZE = 256


def true_offsets(shape: tuple[int, int], params: dict) -> np.ndarray:
    """(H, 3) shift of every row and channel: the bars applied to a picture of x positions."""
    height, width = shape
    coord = np.repeat((np.arange(width, dtype=np.float32) / width)[None, :, None], height, 0)
    moved = glitch_bars.apply(coord.repeat(3, axis=2), None, **params).img
    source = np.round(moved * width).astype(int)
    shift = (np.arange(width)[None, :, None] - source) % width
    shift = np.where(shift > width // 2, shift - width, shift)
    out = np.zeros((height, 3), dtype=int)
    for c in range(3):
        for row in range(height):
            out[row, c] = np.bincount(shift[row, :, c] + width).argmax() - width
    return out


def separate_bars(rng: np.random.Generator, count: int, height: int = SIZE) -> list[dict]:
    """Bars as synth.glitch_bars makes them (4-60 px tall, 4-80 px shift, one channel or all,
    any fill) that do not touch each other."""
    bars, taken = [], np.zeros(height, dtype=bool)
    for _ in range(200):
        if len(bars) == count:
            break
        tall = int(rng.integers(4, 61))
        top = int(rng.integers(0, height - tall))
        if taken[max(0, top - 3) : top + tall + 3].any():
            continue
        taken[top : top + tall] = True
        size = int(rng.integers(4, 81))
        bars.append(
            {
                "y": (top + 0.5) / height,
                "height": tall,
                "shift": size if rng.random() < 0.5 else -size,
                "channel": str(rng.choice(["all", "all", "r", "g", "b"])),
                "fill": str(rng.choice(["wrap", "smear", "black"])),
            }
        )
    return bars


@pytest.mark.parametrize("seed", range(5))
def test_clean_picture_has_no_bands(seed):
    found = glitch_rows.detect(anime_test_image(SIZE, SIZE, seed))
    assert found is None or not found.confident


def test_one_band_is_found_exactly():
    clean = anime_test_image(SIZE, SIZE, 1)
    bar = {"y": 100.5 / SIZE, "height": 30, "shift": 25, "channel": "all", "fill": "wrap"}
    found = glitch_rows.detect(glitch_bars.apply(clean, None, bars=[bar]).img)
    assert found.confident
    (band,) = found.params["bands"]
    assert (band["top"], band["bottom"], band["shift"], band["channel"]) == (100, 130, 25, "all")


def test_a_one_channel_band_says_which():
    clean = anime_test_image(SIZE, SIZE, 2)
    bar = {"y": 60.5 / SIZE, "height": 20, "shift": -18, "channel": "g", "fill": "smear"}
    found = glitch_rows.detect(glitch_bars.apply(clean, None, bars=[bar]).img)
    (band,) = found.params["bands"]
    assert band["channel"] == "g" and band["shift"] == -18


def visible(clean: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """(H, 3): shifting this row of the clean picture by this offset changes it noticeably.
    A flat row looks the same at any shift, so no detector can (or needs to) tell."""
    out = np.zeros(offsets.shape, dtype=bool)
    for c in range(3):
        for row in np.flatnonzero(offsets[:, c]):
            moved = np.roll(clean[row, :, c], offsets[row, c])
            out[row, c] = np.abs(moved - clean[row, :, c]).mean() > 2 / 255
    return out


def test_rows_are_recovered():
    """20 pictures of separate bars, pooled: >= 90% of the visibly shifted rows get their
    shift back (within 1 px), <= 2% of the unshifted rows get a visible wrong one."""
    recovered, wrong = [], []
    for seed in range(20):
        rng = np.random.default_rng(6000 + seed)
        clean = anime_test_image(SIZE, SIZE, seed)
        params = {"bars": separate_bars(rng, int(rng.integers(3, 7)))}
        truth = true_offsets(clean.shape[:2], params)
        found = glitch_rows.detect(glitch_bars.apply(clean, None, **params).img)
        offsets = glitch_rows.offsets(found, SIZE)
        moved = truth != 0
        recovered.append((np.abs(offsets - truth) <= 1)[moved & visible(clean, truth)])
        false = ~moved & (offsets != 0)
        wrong.append((false & visible(clean, np.where(false, offsets, 0)))[~moved])
    assert np.concatenate(recovered).mean() >= 0.9
    assert np.concatenate(wrong).mean() <= 0.02


def test_overlapping_bands_add_up():
    clean = anime_test_image(SIZE, SIZE, 3)
    bars = [
        {"y": 40.5 / SIZE, "height": 40, "shift": 20, "channel": "all", "fill": "wrap"},
        {"y": 60.5 / SIZE, "height": 40, "shift": -15, "channel": "all", "fill": "wrap"},
    ]
    truth = true_offsets(clean.shape[:2], {"bars": bars})
    found = glitch_rows.detect(glitch_bars.apply(clean, None, bars=bars).img)
    assert np.mean(np.abs(glitch_rows.offsets(found, SIZE) - truth) <= 1) >= 0.97


def test_detection_is_json_safe():
    clean = anime_test_image(SIZE, SIZE, 4)
    bar = {"y": 0.3, "height": 25, "shift": 30, "channel": "all", "fill": "black"}
    found = glitch_rows.detect(glitch_bars.apply(clean, None, bars=[bar]).img)
    json.dumps(found.to_dict())
