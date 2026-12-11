"""fft_peaks: periodic patterns found as a lattice of spectrum peaks, and classified."""

import json

import numpy as np
import pytest

from unfilter.detect import fft_peaks
from unfilter.synth.filters import am_halftone, halftone, jpeg, scanlines
from unfilter.synth.samples import anime_test_image


def angle_gap(a: float, b: float, turn: float) -> float:
    """Smallest difference between two directions that repeat every `turn` degrees."""
    return abs((a - b + turn / 2) % turn - turn / 2)


def confident(detections, kind):
    return [d for d in detections if d.type == kind and d.confident]


@pytest.mark.parametrize("seed", range(5))
def test_clean_picture_has_no_confident_pattern(seed):
    detections = fft_peaks.detect(anime_test_image(256, 256, seed))
    assert not confident(detections, "halftone") and not confident(detections, "scanlines")


@pytest.mark.parametrize("period", [2, 3, 4, 5, 6])
def test_scanlines_period_is_found(period):
    clean = anime_test_image(256, 256, period)
    params = {"period": period, "thickness": 1, "strength": 0.3, "offset": 1}
    lined = scanlines.apply(clean, np.random.default_rng(0), **params).img
    (found,) = confident(fft_peaks.detect(lined), "scanlines")
    assert abs(found.params["period"] - period) < 0.01
    assert angle_gap(found.params["angle"], 90.0, 180.0) < 0.5  # horizontal lines


@pytest.mark.parametrize(("period", "angle"), [(5.5, 15.0), (9.0, 45.0), (11.3, 72.0)])
def test_halftone_lattice_is_found(period, angle):
    clean = anime_test_image(256, 256, 7)
    params = {"period": period, "angle": angle, "dot": 0.35, "strength": 0.4, "color": [0, 0, 0]}
    dotted = halftone.apply(clean, np.random.default_rng(0), **params).img
    (found,) = confident(fft_peaks.detect(dotted), "halftone")
    assert abs(found.params["period"] - period) < 0.05
    assert angle_gap(found.params["angle"], angle, 90.0) < 1.0  # a square screen repeats at 90


def test_halftone_and_scanlines_together_give_two_detections():
    clean = anime_test_image(256, 256, 8)
    dots = {"period": 8.0, "angle": 30.0, "dot": 0.35, "strength": 0.4, "color": [0, 0, 0]}
    lines = {"period": 3, "thickness": 1, "strength": 0.3, "offset": 0}
    img = halftone.apply(clean, np.random.default_rng(0), **dots).img
    img = scanlines.apply(img, np.random.default_rng(0), **lines).img
    detections = fft_peaks.detect(img)
    assert len(confident(detections, "halftone")) == 1
    assert len(confident(detections, "scanlines")) == 1


def test_jpeg_blocks_are_not_called_halftone():
    blocky = jpeg.apply(anime_test_image(256, 256, 9), np.random.default_rng(0), quality=10).img
    assert not confident(fft_peaks.detect(blocky), "halftone")


def test_detection_is_json_safe_and_lists_its_peaks():
    clean = anime_test_image(256, 256, 10)
    params = {"period": 4, "thickness": 1, "strength": 0.4, "offset": 0}
    lined = scanlines.apply(clean, np.random.default_rng(0), **params).img
    (found,) = confident(fft_peaks.detect(lined), "scanlines")
    json.dumps(found.to_dict())
    assert found.params["peaks"]  # [[fx, fy, prominence], ...] for the debug spectrum


def same_lattice(found_f1, found_f2, true_f1, true_f2, tol: float = 0.05) -> bool:
    """Two bases span the same lattice when each writes the other with whole numbers."""
    found = np.array([found_f1, found_f2]).T
    true = np.array([true_f1, true_f2]).T
    coefficients = np.linalg.solve(found, true)  # true = found @ coefficients
    whole = np.round(coefficients)
    return bool(
        np.allclose(coefficients, whole, atol=tol) and abs(abs(np.linalg.det(whole)) - 1) < 1e-9
    )


def screen_basis(period: float, angle: float, aspect: float):
    """Frequencies of an am_halftone screen: a square lattice, then y stretched by aspect."""
    t = np.deg2rad(angle)
    return (
        np.array([np.cos(t), np.sin(t) / aspect]) / period,
        np.array([-np.sin(t), np.cos(t) / aspect]) / period,
    )


def test_square_screen_stays_square():
    clean = anime_test_image(256, 256, 11)
    params = {"period": 7.0, "angle": 20.0, "dot": 0.35, "strength": 0.4, "color": [0, 0, 0]}
    dotted = halftone.apply(clean, np.random.default_rng(0), **params).img
    (found,) = confident(fft_peaks.detect(dotted), "halftone")
    f1, f2 = np.array(found.params["f1"]), np.array(found.params["f2"])
    assert abs(f1 @ f2) < 1e-6 and abs(np.hypot(*f1) - np.hypot(*f2)) < 1e-6


@pytest.mark.parametrize(("period", "angle", "aspect"), [(6.2, 45.0, 1.45), (9.0, 20.0, 1.3)])
def test_stretched_screen_is_an_oblique_lattice(period, angle, aspect):
    clean = anime_test_image(320, 320, 12)
    params = {"period": period, "angle": angle, "aspect": aspect, "opacity": 1.0, "region": None}
    screened = am_halftone.apply(clean, np.random.default_rng(0), **params).img
    (found,) = confident(fft_peaks.detect(screened), "halftone")
    true_f1, true_f2 = screen_basis(period, angle, aspect)
    assert same_lattice(found.params["f1"], found.params["f2"], true_f1, true_f2)


def test_local_colour_screen_gets_a_mask_on_its_region():
    clean = anime_test_image(384, 384, 13)
    box = [0.2, 0.25, 0.75, 0.8]
    params = {"period": 6.0, "angle": 45.0, "aspect": 1.0, "opacity": 1.0, "region": box}
    screened = am_halftone.apply(clean, np.random.default_rng(0), **params)
    (found,) = confident(fft_peaks.detect(screened.img), "halftone")
    assert found.mask is not None
    iou = (found.mask & screened.lost_mask).sum() / (found.mask | screened.lost_mask).sum()
    assert iou > 0.7


def test_sample_3_like_screen_is_found():
    # stretched local colour screen, scanlines on top, then a JPEG re-save: like 1000107874.jpg
    clean = anime_test_image(384, 384, 14)
    dots = {
        "period": 6.2,
        "angle": 45.0,
        "aspect": 1.45,
        "opacity": 0.9,
        "region": [0.15, 0.1, 0.85, 0.7],
    }
    img = am_halftone.apply(clean, np.random.default_rng(0), **dots).img
    img = scanlines.apply(img, None, period=4, thickness=1, strength=0.25, offset=0).img
    img = jpeg.apply(img, None, quality=85).img
    detections = fft_peaks.detect(img)
    (screen,) = confident(detections, "halftone")
    assert same_lattice(screen.params["f1"], screen.params["f2"], *screen_basis(6.2, 45.0, 1.45))
    assert len(confident(detections, "scanlines")) == 1
