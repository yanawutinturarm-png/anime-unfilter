"""Presets that mimic the three sample images (steps from docs/taxonomy.md)."""

import json

import numpy as np
import pytest
from conftest import make_clean_image

from unfilter.synth.chain import ChainResult, apply_chain
from unfilter.synth.presets import PRESETS

ORDER = {
    "cyber_glitch": ["posterize", "gradient_map", "glitch_bars", "rgb_split", "grunge_texture"],
    "neon_halftone": [
        "curves",  # brighten first: sample 3 is washed-out bright
        "oversaturate",
        "text_overlay",
        "halftone",
        "scanlines",
        "rgb_split",
        "grain",
    ],
}
BLOCK_FILTERS = {"grayscale_region", "blend_overlay", "color_blend"}


def steps_of(name, seed):
    return PRESETS[name](make_clean_image(72, 96), np.random.default_rng(seed)).steps


@pytest.fixture(params=sorted(PRESETS))
def preset(request):
    return request.param


def test_contract_determinism_and_replay(preset):
    img = make_clean_image(72, 96)
    a = PRESETS[preset](img, np.random.default_rng(4))
    b = PRESETS[preset](img, np.random.default_rng(4))
    assert isinstance(a, ChainResult) and a.steps == b.steps and np.array_equal(a.img, b.img)
    assert a.img.dtype == np.float32 and a.img.shape == img.shape
    assert a.img.min() >= 0 and a.img.max() <= 1
    replay = apply_chain(img, json.loads(json.dumps(a.steps)))
    assert np.array_equal(replay.img, a.img)


@pytest.mark.parametrize("name", sorted(ORDER))
def test_step_order(name):
    for seed in range(5):
        assert [s["filter"] for s in steps_of(name, seed)] == ORDER[name]


def test_eva_blocks_grid_cells_then_grain_then_jpeg():
    for seed in range(15):
        steps = steps_of("eva_blocks", seed)
        blocks, grain, jpeg = steps[:-2], steps[-2], steps[-1]
        assert grain["filter"] == "grain"
        assert jpeg["filter"] == "jpeg" and 60 <= jpeg["params"]["quality"] <= 85
        assert {s["filter"] for s in blocks} <= BLOCK_FILTERS
        boxes = {tuple(s["params"]["box"]) for s in blocks}
        assert 3 <= len(boxes) <= 6  # 3-6 different grid cells
        assert len({v for b in boxes for v in (b[0], b[2])}) <= 4  # one shared grid
        assert any(s["filter"] == "grayscale_region" for s in blocks)  # always a gray block


def test_eva_gray_blocks_are_lightened_and_multiply_is_light():
    for seed in range(15):
        steps = steps_of("eva_blocks", seed)
        gray_boxes = {tuple(s["params"]["box"]) for s in steps if s["filter"] == "grayscale_region"}
        screens = {
            tuple(s["params"]["box"])
            for s in steps
            if s["filter"] == "blend_overlay" and s["params"]["mode"] == "screen"
        }
        assert gray_boxes <= screens  # every gray block gets a light screen on top
        for s in steps:
            if s["filter"] == "blend_overlay" and s["params"]["mode"] == "multiply":
                assert s["params"]["opacity"] <= 0.7


def test_neon_split_is_big():
    for seed in range(10):
        split = next(s for s in steps_of("neon_halftone", seed) if s["filter"] == "rgb_split")
        assert abs(split["params"]["shift_r"][0]) >= 10 and abs(split["params"]["shift_b"][0]) >= 10


def test_cyber_is_mostly_black_with_cracks_not_blotches():
    for seed in range(10):
        steps = {s["filter"]: s["params"] for s in steps_of("cyber_glitch", seed)}
        ramp = steps["gradient_map"]
        dark = [c for c in ramp["colors"] if sum(c) < 0.2]
        assert len(dark) >= 2 and ramp["positions"][1] >= 0.3  # black holds up to >= 30% luma
        grunge = steps["grunge_texture"]
        assert grunge["coverage"] <= 0.1 and grunge["cracks"] >= 6
