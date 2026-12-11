"""Round trip: clean -> halftone / scanlines -> fft_peaks + notch ≈ clean (SSIM > 0.93)."""

import numpy as np
import pytest
from scipy import ndimage

from unfilter.detect import fft_peaks
from unfilter.inverse import notch
from unfilter.metrics import psnr, ssim
from unfilter.report import Detection, FilterReport
from unfilter.synth.color import lum
from unfilter.synth.filters import halftone, scanlines
from unfilter.synth.samples import anime_test_image


def restore(img: np.ndarray) -> tuple[np.ndarray, FilterReport]:
    report = FilterReport.empty(img.shape)
    for detection in fft_peaks.detect(img):
        report = report.with_detection(detection)
    return notch.apply(img, report)


@pytest.mark.parametrize("seed", range(20))
def test_halftone_round_trip(seed):
    clean = anime_test_image(256, 256, seed)
    dotted = halftone.apply(clean, np.random.default_rng(2000 + seed))
    restored, report = restore(dotted.img)
    assert ssim(clean, restored) > 0.93, dotted.params
    assert "notch" in report.stages


@pytest.mark.parametrize("seed", range(20))
def test_scanlines_round_trip(seed):
    clean = anime_test_image(256, 256, seed)
    lined = scanlines.apply(clean, np.random.default_rng(3000 + seed))
    restored, report = restore(lined.img)
    assert ssim(clean, restored) > 0.93, lined.params
    assert "notch" in report.stages


@pytest.mark.parametrize("seed", range(5))
def test_no_ringing_next_to_line_art(seed):
    # Ringing from frequency cuts shows up as error right beside dark lines; the band there
    # must not be much worse than the rest of the picture.
    clean = anime_test_image(256, 256, seed)
    dotted = halftone.apply(clean, np.random.default_rng(2000 + seed))
    restored, _ = restore(dotted.img)
    dark = lum(clean) < 0.15
    band = ndimage.binary_dilation(dark, iterations=3) & ~dark
    rest = ~ndimage.binary_dilation(dark, iterations=3)
    assert psnr(clean, restored, band) > psnr(clean, restored, rest) - 3.0


def test_uncertain_detection_is_only_noted():
    img = anime_test_image(128, 128, 1)
    weak = Detection("halftone", {"f1": [0.1, 0.0], "f2": [0.0, 0.1], "period": 10.0}, 0.2)
    out, report = notch.apply(img, FilterReport.empty(img.shape).with_detection(weak))
    assert np.array_equal(out, img) and report.stages == ()
    assert any("halftone" in note for note in report.notes)


def test_no_detection_changes_nothing():
    img = anime_test_image(64, 64, 2)
    out, report = notch.apply(img, FilterReport.empty(img.shape))
    assert np.array_equal(out, img) and report.stages == () and report.notes == ()


def test_gaussian_notch_removes_a_stripe_and_keeps_the_rest():
    # The prompt's notch, kept as the fallback: a smooth Gaussian hole at each lattice point.
    yy, xx = np.mgrid[0:128, 0:128]
    base = anime_test_image(128, 128, 3)
    stripe = 0.1 * np.sin(2 * np.pi * (xx * 0.125 + yy * 0.25))[..., None]
    out = notch.gaussian_notch(base + stripe, [(0.125, 0.25)], radius=2.0)
    assert psnr(base, np.clip(out, 0, 1)) > psnr(base, np.clip(base + stripe, 0, 1)) + 10
