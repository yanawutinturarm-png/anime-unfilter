"""detect/regions: straight lines where one side of the picture is a colour transform of the
other, and the regions they cut out."""

import json

import numpy as np
import pytest

from unfilter.detect import regions
from unfilter.synth.base import box_slices
from unfilter.synth.filters import blend_overlay, color_blend, grayscale_region
from unfilter.synth.presets import EVA_TINTS, eva_blocks
from unfilter.synth.samples import anime_test_image, clean_test_image

SIZE = 320
BOX = [0.25, 0.3, 0.7, 0.8]  # x0, y0, x1, y1 as fractions
KINDS = ("multiply", "overlay", "screen", "color", "grayscale")


def with_block(img: np.ndarray, kind: str, box=BOX) -> np.ndarray:
    """One block as eva_blocks draws them."""
    if kind == "grayscale":
        gray = grayscale_region.apply(img, None, box=box).img
        lighten = {"mode": "screen", "color": [0.55] * 3, "opacity": 0.7, "box": box}
        return blend_overlay.apply(gray, None, **lighten).img
    if kind == "color":
        return color_blend.apply(img, None, color=EVA_TINTS["teal"], opacity=0.85, box=box).img
    tint = {"multiply": "maroon", "overlay": "red", "screen": "beige"}[kind]
    params = {"mode": kind, "color": EVA_TINTS[tint], "opacity": 0.6, "box": box}
    return blend_overlay.apply(img, None, **params).img


def box_mask(shape: tuple[int, ...], box) -> np.ndarray:
    rows, cols = box_slices(box, shape)
    mask = np.zeros(shape[:2], dtype=bool)
    mask[rows, cols] = True
    return mask


def best_iou(labels: np.ndarray, mask: np.ndarray) -> float:
    """IoU of the mask with the region covering most of it."""
    label = np.bincount(labels[mask]).argmax()
    region = labels == label
    return float((region & mask).sum() / (region | mask).sum())


def true_sides(steps: list[dict], shape: tuple[int, ...]) -> list[tuple[str, int, int, int]]:
    """(axis, position, start, stop) of every box side inside the picture."""
    height, width = shape[:2]
    sides = set()
    for step in steps:
        box = step["params"].get("box")
        if box is None:
            continue
        rows, cols = box_slices(box, shape)
        for x in (cols.start, cols.stop):
            if 0 < x < width:
                sides.add(("v", x, rows.start, rows.stop))
        for y in (rows.start, rows.stop):
            if 0 < y < height:
                sides.add(("h", y, cols.start, cols.stop))
    return sorted(sides)


@pytest.mark.parametrize("kind", KINDS)
def test_one_block_is_found(kind):
    img = with_block(anime_test_image(SIZE, SIZE, 1), kind)
    found = regions.detect(img)
    assert found is not None and found.confident
    labels = regions.labels(img.shape, found.params["lines"])
    assert best_iou(labels, box_mask(img.shape, BOX)) >= 0.9


def test_a_block_on_the_border_is_found():
    box = [0.0, 0.0, 0.55, 0.6]
    img = with_block(anime_test_image(SIZE, SIZE, 2), "multiply", box)
    found = regions.detect(img)
    labels = regions.labels(img.shape, found.params["lines"])
    assert best_iou(labels, box_mask(img.shape, box)) >= 0.9


def test_block_edges_are_found_through_grain_and_jpeg():
    """eva_blocks (3-6 grid cells, grain, JPEG), pooled over 8 pictures: >= 80% of the length
    of the block edges lies on a line found (within 2 px)."""
    found_length = total = 0
    for seed in range(8):
        result = eva_blocks(anime_test_image(SIZE, SIZE, 10 + seed), np.random.default_rng(seed))
        found = regions.detect(result.img)
        lines = [] if found is None else found.params["lines"]
        for axis, pos, start, stop in true_sides(result.steps, result.img.shape):
            covered = np.zeros(stop - start, dtype=bool)
            for line in lines:
                if line["axis"] == axis and abs(line["pos"] - pos) <= 2:
                    lo, hi = max(start, line["start"]), min(stop, line["stop"])
                    covered[max(lo - start, 0) : max(hi - start, 0)] = True
            found_length += covered.sum()
            total += stop - start
    assert found_length / total >= 0.8


@pytest.mark.parametrize("seed", range(4))
def test_clean_pictures_have_no_blocks(seed):
    for img in (anime_test_image(SIZE, SIZE, 20 + seed), clean_test_image(SIZE, SIZE, seed)):
        found = regions.detect(img)
        assert found is None or not found.confident


def test_lines_cut_the_picture_into_regions():
    shape = (100, 100)
    full_v = {"axis": "v", "pos": 50, "start": 0, "stop": 100}
    full_h = {"axis": "h", "pos": 40, "start": 0, "stop": 100}
    assert regions.labels(shape, [full_v]).max() == 1  # two regions
    assert regions.labels(shape, [full_v, full_h]).max() == 3  # a cross: four
    half_h = {"axis": "h", "pos": 40, "start": 0, "stop": 50}
    assert regions.labels(shape, [full_v, half_h]).max() == 2  # a T: three
    square = [
        {"axis": "v", "pos": 20, "start": 10, "stop": 30},
        {"axis": "v", "pos": 40, "start": 10, "stop": 30},
        {"axis": "h", "pos": 10, "start": 20, "stop": 40},
        {"axis": "h", "pos": 30, "start": 20, "stop": 40},
    ]
    labels = regions.labels(shape, square)
    assert labels.max() == 1 and (labels == labels[15, 25]).sum() == 400  # 20 x 20 inside
    dangling = {"axis": "v", "pos": 50, "start": 0, "stop": 30}
    assert regions.labels(shape, [dangling]).max() == 0  # cuts nothing


def test_detection_is_json_safe():
    found = regions.detect(with_block(anime_test_image(SIZE, SIZE, 3), "overlay"))
    json.dumps(found.to_dict())
