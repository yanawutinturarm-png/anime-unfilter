"""Metrics on cases with known answers."""

import math

import numpy as np
import pytest
from conftest import make_clean_image

from unfilter import metrics

IMG = make_clean_image(64, 96)


def test_psnr_identical_is_infinite_and_known_offset():
    assert math.isinf(metrics.psnr(IMG, IMG))
    shifted = np.clip(IMG + 0.1, 0, 1)
    flat = np.full((10, 10, 3), 0.5, dtype=np.float32)
    # MSE = 0.1^2 = 0.01 -> PSNR = 10 * log10(1 / 0.01) = 20 dB
    assert metrics.psnr(flat, flat + 0.1) == pytest.approx(20.0, abs=1e-4)
    assert metrics.psnr(IMG, shifted) < 30


def test_psnr_mask_looks_only_inside():
    damaged = IMG.copy()
    damaged[:, :48] = 0.0
    right = np.zeros(IMG.shape[:2], dtype=bool)
    right[:, 48:] = True
    assert math.isinf(metrics.psnr(IMG, damaged, mask=right))
    assert metrics.psnr(IMG, damaged, mask=~right) < 15


def test_empty_mask_gives_none():
    nothing = np.zeros(IMG.shape[:2], dtype=bool)
    assert metrics.psnr(IMG, IMG, mask=nothing) is None
    assert metrics.ssim(IMG, IMG, mask=nothing) is None
    assert metrics.delta_e(IMG, IMG, mask=nothing) is None


def test_ssim_identical_is_one_noise_is_lower():
    assert metrics.ssim(IMG, IMG) == pytest.approx(1.0)
    noisy = np.clip(IMG + np.random.default_rng(0).normal(0, 0.1, IMG.shape), 0, 1)
    assert metrics.ssim(IMG, noisy.astype(np.float32)) < 0.8


def test_ssim_works_on_tiny_images():
    tiny = IMG[:5, :5]
    assert metrics.ssim(tiny, tiny) == pytest.approx(1.0)


# CIEDE2000 test data, Sharma, Wu & Dalal (2005), Color Res. Appl. 30(1), table 1.
SHARMA = [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),  # pair 1
    ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),  # pair 7
    ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),  # pair 17
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),  # pair 25
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),  # pair 34
]


@pytest.mark.parametrize(("lab1", "lab2", "expected"), SHARMA)
def test_ciede2000_matches_published_values(lab1, lab2, expected):
    value = metrics.delta_e_lab(np.array([lab1]), np.array([lab2]))[0]
    assert value == pytest.approx(expected, abs=1e-4)


def test_delta_e_identical_and_mean_p95():
    zero = metrics.delta_e(IMG, IMG)
    assert zero.mean == pytest.approx(0.0, abs=1e-6) and zero.p95 == pytest.approx(0.0, abs=1e-6)
    tinted = IMG * np.array([1.0, 0.8, 0.8], dtype=np.float32)
    shifted = metrics.delta_e(IMG, tinted)
    assert shifted.mean > 3 and shifted.p95 >= shifted.mean


def test_lpips_is_optional():
    value = metrics.lpips(IMG, IMG)
    assert value is None or value == pytest.approx(0.0, abs=1e-3)


def test_region_report_splits_kept_and_lost():
    restored = IMG.copy()
    lost = np.zeros(IMG.shape[:2], dtype=bool)
    lost[:20] = True
    restored[:20] = 0.0  # the lost part is badly restored, the rest perfectly
    report = metrics.region_report(IMG, restored, lost)
    assert math.isinf(report["kept"]["psnr"]) and report["kept"]["de_mean"] == pytest.approx(0)
    assert report["lost"]["psnr"] < 15 and report["lost"]["de_mean"] > 10
    assert report["kept"]["share"] == pytest.approx(44 / 64)
    assert report["lost"]["share"] == pytest.approx(20 / 64)
    none_lost = metrics.region_report(IMG, IMG, np.zeros(IMG.shape[:2], dtype=bool))
    assert none_lost["lost"] is None


def test_patch_distance_needs_the_model(monkeypatch):
    """Off in tests outside @gpu (UNFILTER_LEARNED=off), and without the weights: like LPIPS, it
    is a number some PCs do not have, so no result may depend on it."""
    from unfilter.search import embed

    assert metrics.patch_distance(IMG, IMG) is None
    monkeypatch.delenv("UNFILTER_LEARNED")

    def not_fetched():
        raise embed.ModelMissing("not on this PC")

    monkeypatch.setattr(embed, "local_weights", not_fetched)
    assert metrics.patch_distance(IMG, IMG) is None


@pytest.mark.gpu
def test_patch_distance_ranks_as_the_eye_does():
    """0 for the same picture; a soft fill is nearer than a foreign object, though PSNR can say
    the opposite for a good drawing that is a little off."""
    import cv2

    from unfilter.synth.samples import anime_test_image

    img = anime_test_image(320, 320, 3)
    other = anime_test_image(320, 320, 8)
    hole = np.zeros(img.shape[:2], dtype=bool)
    hole[90:230, 90:230] = True
    soft = np.where(hole[..., None], cv2.GaussianBlur(img, (0, 0), 2.0), img)
    foreign = np.where(hole[..., None], other, img)
    same = metrics.patch_distance(img, img, hole)
    near, far = metrics.patch_distance(soft, img, hole), metrics.patch_distance(foreign, img, hole)
    assert same < 1e-3 and same < near < far
    assert metrics.patch_distance(img, img, np.zeros_like(hole)) is None
    assert metrics.patch_distance(img, img) < 1e-3  # no mask: the whole picture
    tiny = anime_test_image(8, 10, 3)  # smaller than one patch still gives a number
    assert metrics.patch_distance(tiny, tiny) < 1e-3
