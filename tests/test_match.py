"""match: find a picture inside a reference, and tell whether it is the very same picture."""

import cv2
import numpy as np

from unfilter import match
from unfilter.synth.filters import blend_overlay, grain, grayscale_region
from unfilter.synth.samples import anime_test_image

SIZE = 256


def framed(picture: np.ndarray, scale: float = 1.25) -> tuple[np.ndarray, tuple[int, int]]:
    """The picture enlarged inside a bigger frame of another picture, and where it went."""
    canvas = anime_test_image(420, 560, 99).copy()
    side = int(SIZE * scale)
    big = np.clip(cv2.resize(picture, (side, side), interpolation=cv2.INTER_CUBIC), 0, 1)
    canvas[50 : 50 + side, 140 : 140 + side] = big
    return canvas, (140, 50)


def edited(clean: np.ndarray) -> np.ndarray:
    """A recoloured, grainy edit of the picture, as sample 2 is of its frame."""
    img = grayscale_region.apply(clean, None, box=[0.0, 0.0, 0.5, 0.6]).img
    params = {"mode": "multiply", "color": [0.45, 0.1, 0.13], "opacity": 0.6}
    img = blend_overlay.apply(img, None, **params, box=[0.5, 0.0, 1.0, 1.0]).img
    return grain.apply(img, None, sigma=0.03, mono=False, noise_seed=3).img


def test_a_picture_is_found_inside_a_bigger_frame():
    clean = anime_test_image(SIZE, SIZE, 1)
    canvas, _ = framed(clean)
    aligned, score = match.line_up(canvas, clean)
    assert aligned is not None and score > 0.8
    assert np.abs(aligned - clean).mean() < 0.03


def test_an_edit_of_the_frame_is_the_same_picture():
    clean = anime_test_image(SIZE, SIZE, 2)
    canvas, _ = framed(clean)
    img = edited(clean)
    aligned, _ = match.line_up(canvas, img)
    assert match.same_picture(aligned, img)


def test_a_nearby_frame_is_not_the_same_picture():
    """The same scene a moment later: a part of the drawing has moved."""
    clean = anime_test_image(SIZE, SIZE, 3)
    later = clean.copy()
    later[60:200, 120:250] = np.roll(clean[60:200, 120:250], (14, -18), axis=(0, 1))
    canvas, _ = framed(later)
    img = edited(clean)
    aligned, _ = match.line_up(canvas, img)
    assert aligned is None or not match.same_picture(aligned, img)


def test_another_picture_is_not_found():
    aligned, _ = match.line_up(anime_test_image(420, 560, 5), anime_test_image(SIZE, SIZE, 6))
    assert aligned is None


def test_refine_makes_a_footprint_off_the_search_grid_exact():
    """Enlarged 1.237x at a fractional place: the search grid lands on whole pixels and 0.5%
    zoom steps; refine (ECC) reaches the true map and halves the error left."""
    clean = anime_test_image(SIZE, SIZE, 4)
    canvas = anime_test_image(420, 560, 98).copy()
    scale, left, top = 1.237, 131.4, 47.7
    true_map = np.float32(
        [[scale, 0, left - 0.5 + 0.5 * scale], [0, scale, top - 0.5 + 0.5 * scale]]
    )
    flags, border = cv2.INTER_CUBIC, cv2.BORDER_TRANSPARENT
    cv2.warpAffine(clean, true_map, (560, 420), dst=canvas, flags=flags, borderMode=border)
    canvas = np.clip(canvas, 0, 1)
    _, box = match.locate(canvas, clean)
    plain = match.box_map(box, clean.shape)
    exact, correlation = match.refine(canvas, clean, plain)
    inner = (slice(4, -4), slice(4, -4))
    error = {
        name: np.abs(match.warp(canvas, mapping, clean.shape) - clean)[inner].mean()
        for name, mapping in (("plain", plain), ("exact", exact))
    }
    assert correlation > 0.95
    assert np.abs(exact - true_map).max() < 0.3  # px for the offsets; the zoom to 0.3 / 256
    assert error["exact"] < 0.7 * error["plain"] and error["exact"] < 0.01
