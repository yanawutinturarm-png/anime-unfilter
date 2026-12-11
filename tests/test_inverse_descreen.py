"""Round trip for colour / AM screens: clean -> am_halftone -> fft_peaks + notch (descreen).

Detail finer than a screen cell is gone, so the target is not the clean picture but the
best that can come back: the clean picture low-passed to the screen's zone."""

import numpy as np
import pytest
from scipy import ndimage

from unfilter.detect import fft_peaks
from unfilter.inverse import descreen, notch
from unfilter.metrics import psnr
from unfilter.report import FilterReport
from unfilter.synth.filters import am_halftone
from unfilter.synth.samples import anime_test_image


def screen_basis(period: float, angle: float, aspect: float):
    t = np.deg2rad(angle)
    return (
        np.array([np.cos(t), np.sin(t) / aspect]) / period,
        np.array([-np.sin(t), np.cos(t) / aspect]) / period,
    )


def restore(img: np.ndarray) -> tuple[np.ndarray, FilterReport]:
    report = FilterReport.empty(img.shape)
    for detection in fft_peaks.detect(img):
        report = report.with_detection(detection)
    return notch.apply(img, report)


@pytest.mark.parametrize("seed", range(20))
def test_am_screen_round_trip(seed):
    clean = anime_test_image(320, 320, seed)
    screened = am_halftone.apply(clean, np.random.default_rng(4000 + seed))
    p = screened.params
    restored, report = restore(screened.img)
    ideal = descreen.zone_lowpass(clean, *screen_basis(p["period"], p["angle"], p["aspect"]))
    cell = p["period"] * p["aspect"]
    inside = ndimage.binary_erosion(screened.lost_mask, iterations=int(2 * cell))
    # 4 cells: the presence map is blurred over ~1.5 cells, the descreen fades over 1 more
    outside = ~ndimage.binary_dilation(screened.lost_mask, iterations=int(4 * cell))
    if inside.any():
        assert psnr(ideal, restored, inside) > 30.0, p
    if outside.sum() > 1000:
        assert psnr(screened.img, restored, outside) > 45.0, p  # untouched outside the screen
    assert "descreen" in report.stages, p


def test_report_marks_the_screen_lost_and_says_why():
    clean = anime_test_image(320, 320, 3)
    params = {"period": 6.0, "angle": 45.0, "aspect": 1.4, "opacity": 1.0, "region": None}
    screened = am_halftone.apply(clean, np.random.default_rng(0), **params)
    _, report = restore(screened.img)
    assert report.lost_info_mask.mean() > 0.9
    assert any("AM" in note for note in report.notes)


def test_zone_lowpass_removes_the_lattice_and_keeps_slow_shading():
    yy, xx = np.mgrid[0:256, 0:256]
    f1, f2 = screen_basis(8.0, 30.0, 1.0)
    shading = (0.3 + 0.4 * xx / 255)[..., None].repeat(3, axis=2)
    dots = 0.1 * np.cos(2 * np.pi * (f1[0] * xx + f1[1] * yy))[..., None]
    out = descreen.zone_lowpass(shading + dots, f1, f2)
    assert psnr(shading, out) > 40.0
