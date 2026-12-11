"""Round trip: clean -> glitch_bars -> detect/glitch_rows + inverse/glitch."""

import numpy as np
import pytest
from test_detect_glitch_rows import SIZE, separate_bars

from unfilter.detect import glitch_rows
from unfilter.inverse import glitch
from unfilter.metrics import psnr
from unfilter.report import Detection, FilterReport
from unfilter.synth.filters import glitch_bars
from unfilter.synth.samples import anime_test_image


def restore(img: np.ndarray) -> tuple[np.ndarray, FilterReport]:
    report = FilterReport.empty(img.shape)
    found = glitch_rows.detect(img)
    if found is not None:
        report = report.with_detection(found)
    return glitch.apply(img, report)


def told(bars: list[dict]) -> Detection:
    """The bands exactly as the filter made them (tests the inverse on its own)."""
    bands = [
        {
            "top": int(bar["y"] * SIZE),
            "bottom": int(bar["y"] * SIZE) + bar["height"],
            "shift": bar["shift"],
            "channel": bar["channel"],
            "confidence": 1.0,
        }
        for bar in bars
    ]
    return Detection("glitch_bars", {"bands": bands}, 1.0)


def glitched_case(seed: int) -> tuple[np.ndarray, list[dict], object]:
    rng = np.random.default_rng(7000 + seed)
    clean = anime_test_image(SIZE, SIZE, seed)
    bars = separate_bars(rng, int(rng.integers(3, 7)))
    return clean, bars, glitch_bars.apply(clean, None, bars=bars)


@pytest.mark.parametrize("seed", range(20))
def test_known_bands_slide_back_exactly(seed):
    clean, bars, glitched = glitched_case(seed)
    report = FilterReport.empty(clean.shape).with_detection(told(bars))
    restored, report = glitch.apply(glitched.img, report)
    kept = ~(glitched.lost_mask | report.lost_info_mask)
    assert psnr(clean, restored, kept) > 50.0
    assert "glitch" in report.stages


def test_detect_and_restore():
    """Detection included: most pictures come back whole (a missed band leaves its rows
    shifted; detect/glitch_rows' own test counts those rows)."""
    scores = []
    for seed in range(20):
        clean, _, glitched = glitched_case(seed)
        restored, report = restore(glitched.img)
        scores.append(psnr(clean, restored, ~(glitched.lost_mask | report.lost_info_mask)))
    assert np.median(scores) > 35.0


def test_filled_strips_are_marked_lost():
    rng = np.random.default_rng(1)
    clean = anime_test_image(SIZE, SIZE, 5)
    bars = separate_bars(rng, 5)
    for bar in bars:
        bar["fill"] = str(rng.choice(["smear", "black"]))
    glitched = glitch_bars.apply(clean, None, bars=bars)
    report = FilterReport.empty(clean.shape).with_detection(told(bars))
    _, report = glitch.apply(glitched.img, report)
    # the filter marks the strip where it filled; after shifting back that strip sits on
    # the other side of the band, so compare row by row: the same rows, the same amount
    lost_rows = glitched.lost_mask.sum(axis=1)
    found_rows = report.lost_info_mask.sum(axis=1)
    rows = lost_rows > 0
    assert np.mean(found_rows[rows] >= lost_rows[rows] - 1) >= 0.9


def test_wrapped_strips_are_kept():
    rng = np.random.default_rng(2)
    # a faint texture everywhere: a wrapped strip of perfectly flat colour looks just like
    # a smeared one (and marking it lost is harmless), so give every strip some picture
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    texture = 0.03 * np.sin(x / 3.0 + y / 5.0)[..., None]
    clean = np.clip(anime_test_image(SIZE, SIZE, 6) + texture, 0, 1).astype(np.float32)
    bars = separate_bars(rng, 5)
    for bar in bars:
        bar["fill"] = "wrap"
    glitched = glitch_bars.apply(clean, None, bars=bars)
    report = FilterReport.empty(clean.shape).with_detection(told(bars))
    _, report = glitch.apply(glitched.img, report)
    assert not report.lost_info_mask.any()


def test_no_detection_changes_nothing():
    img = anime_test_image(64, 64, 2)
    out, report = glitch.apply(img, FilterReport.empty(img.shape))
    assert np.array_equal(out, img) and report.stages == ()


def test_uncertain_bands_are_only_noted():
    img = anime_test_image(64, 64, 3)
    band = {"top": 10, "bottom": 20, "shift": 7, "channel": "all", "confidence": 0.2}
    weak = Detection("glitch_bars", {"bands": [band]}, 0.2)
    out, report = glitch.apply(img, FilterReport.empty(img.shape).with_detection(weak))
    assert np.array_equal(out, img) and report.stages == ()
    assert any("glitch" in note for note in report.notes)
