"""Search variants on synthetic images: one clean quadrant among three filtered ones."""

from io import BytesIO

import numpy as np
import pytest
from conftest import make_clean_image
from PIL import Image

from unfilter.search.variants import (
    VARIANT_NAMES,
    center_box,
    draw_crop_scores,
    encode_jpeg,
    make_variants,
    score_crops,
)


def quadrant_image(size: int = 256) -> np.ndarray:
    """TL grayscale, TR maroon multiply tint, BL oversaturated + clipped, BR untouched."""
    img = make_clean_image(size, size)
    half = size // 2
    tl = img[:half, :half]
    img[:half, :half] = tl @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)[:, None]
    img[:half, half:] *= np.array([0.55, 0.12, 0.18], dtype=np.float32)
    bl = img[half:, :half]
    mean = bl.mean(axis=-1, keepdims=True)
    img[half:, :half] = np.clip(mean + 2.5 * (bl - mean), 0, 1)
    return img


def test_least_filtered_picks_the_clean_quadrant():
    variants, _ = make_variants(quadrant_image())
    least = {v.name: v for v in variants}["least_filtered"]
    assert least.box == (128, 128, 256, 256)


def test_each_filter_raises_its_own_score_term():
    scores = {s.box: s for s in score_crops(quadrant_image())}
    gray, tinted = scores[(0, 0, 128, 128)], scores[(128, 0, 256, 128)]
    saturated, clean = scores[(0, 128, 128, 256)], scores[(128, 128, 256, 256)]
    assert gray.gray > 0.9
    assert tinted.tint > clean.tint + 0.3
    assert saturated.clipped > 0.3
    assert clean.gray < 0.05 and clean.clipped < 0.01
    assert len(scores) == 9


def test_mostly_black_window_is_not_picked():
    """Live check, sample 1: a nearly black crop scored 'clean' (no color to judge) and then
    matched unrelated dark anime frames at 87% on trace.moe. Empty crops must lose."""
    img = make_clean_image()
    img[128:, :128] *= 0.03  # bottom-left: almost black ...
    img[128:, :128][::16] = [0.9, 0.2, 0.6]  # ... with thin colored lines (glitch fringes)
    img[128:, :128][:: 16 + 7] = [0.1, 0.8, 0.9]
    img[:128] *= np.array([1.0, 0.8, 0.3], dtype=np.float32)  # top half: yellow tint
    img[128:, 128:] *= np.array([0.3, 0.7, 1.0], dtype=np.float32)  # bottom-right: blue tint
    scores = {s.box: s for s in score_crops(img)}
    assert scores[(0, 128, 128, 256)].empty > 0.8
    least = {v.name: v for v in make_variants(img)[0]}["least_filtered"]
    assert least.box != (0, 128, 128, 256)


def test_mostly_empty_crops_are_marked_skip():
    """Sample 1 is black + yellow everywhere: no clean window exists, and the 'best' one is
    80% black. Crops like that are not worth a search; full-frame variants always are."""
    img = make_clean_image() * 0.03
    img[::16] = [0.9, 0.2, 0.6]
    variants = {v.name: v for v in make_variants(img)[0]}
    assert "near-black/white" in variants["least_filtered"].skip
    assert variants["center"].skip
    assert variants["full"].skip is None
    assert variants["grayscale"].skip is None


def test_normal_image_skips_nothing():
    assert all(v.skip is None for v in make_variants(make_clean_image())[0])


def test_variants_have_expected_names_shapes_and_range():
    img = make_clean_image(200, 300)
    variants, _ = make_variants(img)
    assert [v.name for v in variants] == list(VARIANT_NAMES)
    for v in variants:
        x0, y0, x1, y1 = v.box
        assert v.image.shape == (y1 - y0, x1 - x0, 3)
        assert v.image.dtype == np.float32
        assert v.image.min() >= 0.0 and v.image.max() <= 1.0


def test_grayscale_variant_has_no_color():
    gray = {v.name: v for v in make_variants(make_clean_image())[0]}["grayscale"].image
    assert np.allclose(gray[..., 0], gray[..., 1]) and np.allclose(gray[..., 1], gray[..., 2])


def test_center_box_is_the_middle_60_percent():
    assert center_box(300, 200) == (60, 40, 240, 160)


@pytest.mark.parametrize(("size", "expected"), [((600, 1000), (640, 384)), ((50, 100), (100, 50))])
def test_encode_jpeg_only_shrinks(size, expected):
    data = encode_jpeg(np.full((*size, 3), 0.5, dtype=np.float32), max_side=640)
    with Image.open(BytesIO(data)) as im:
        assert im.format == "JPEG"
        assert im.size == expected


def test_crop_score_overlay_keeps_image_shape():
    img = make_clean_image(120, 160)
    overlay = draw_crop_scores(img, score_crops(img))
    assert overlay.shape == img.shape
    assert overlay.dtype == np.float32
