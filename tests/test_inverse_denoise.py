"""Round trip: clean -> grain -> detect/noise + inverse/denoise; line art must survive."""

import numpy as np
import pytest

from unfilter.detect import noise
from unfilter.inverse import denoise
from unfilter.metrics import psnr
from unfilter.report import Detection, FilterReport
from unfilter.synth.filters import grain, jpeg
from unfilter.synth.samples import anime_test_image

WIDTHS = (1, 2, 3)  # px, black lines like anime line art


def line_image(size: int = 160) -> tuple[np.ndarray, list]:
    """Soft gradient background with horizontal black lines 1, 2 and 3 px wide; returns the
    image and the rows of each line."""
    yy, xx = np.mgrid[0:size, 0:size] / size
    img = np.stack([0.55 + 0.2 * xx, 0.6 + 0.1 * yy, 0.5 + 0.15 * (xx + yy) / 2], axis=-1)
    rows = []
    for k, width in enumerate(WIDTHS):
        top = 30 + 45 * k
        img[top : top + width] = 0.05
        rows.append((top, width))
    return img.astype(np.float32), rows


def line_profile(img: np.ndarray, top: int, width: int) -> tuple[float, float]:
    """(depth, width) of a horizontal line from its column-averaged brightness dip: depth =
    background - darkest row, width = dip area / depth (sub-pixel)."""
    luma = img.mean(axis=2)[:, 20:-20].mean(axis=1)
    window = luma[top - 6 : top + width + 6]
    background = np.median(np.concatenate([window[:3], window[-3:]]))
    depth = background - window.min()
    return depth, float(np.sum(np.clip(background - window, 0, None)) / depth)


def restore(img: np.ndarray) -> tuple[np.ndarray, FilterReport]:
    report = FilterReport.empty(img.shape)
    detection = noise.detect(img)
    if detection is not None:
        report = report.with_detection(detection)
    return denoise.apply(img, report)


@pytest.mark.parametrize("seed", range(20))
def test_grain_round_trip(seed):
    clean = anime_test_image(256, 256, seed)
    noisy = grain.apply(clean, np.random.default_rng(5000 + seed))
    restored, report = restore(noisy.img)
    gain = psnr(clean, restored) - psnr(clean, noisy.img)
    if noisy.params["sigma"] >= 5 / 255:
        assert gain > 6.0, (noisy.params, gain)  # at least 3/4 of the noise power gone
    else:
        # faint grain (3-5 / 255) is near the denoiser's own error: the picture is already
        # ~38 dB; it must still gain and end up very clean
        assert gain > 4.0 and psnr(clean, restored) > 40.0, (noisy.params, gain)
    assert "denoise" in report.stages


@pytest.mark.parametrize("mono", [True, False])
def test_line_art_keeps_its_contrast_and_width(mono):
    clean, rows = line_image()
    noisy = grain.apply(clean, None, sigma=0.04, mono=mono, noise_seed=4).img
    restored, _ = restore(noisy)
    for top, width in rows:
        depth, size = line_profile(clean, top, width)
        new_depth, new_size = line_profile(restored, top, width)
        assert new_depth > 0.9 * depth, (width, new_depth / depth)
        assert abs(new_size - size) < 0.5, (width, size, new_size)


def test_clean_picture_is_left_alone():
    clean = anime_test_image(128, 128, 1)
    restored, report = restore(clean)
    assert np.array_equal(restored, clean) and report.stages == ()


def test_uncertain_grain_is_only_noted():
    img = anime_test_image(64, 64, 2)
    weak = Detection("grain", {"sigma": 0.004, "sigma_luma": 0.004, "sigma_chroma": 0.0}, 0.2)
    out, report = denoise.apply(img, FilterReport.empty(img.shape).with_detection(weak))
    assert np.array_equal(out, img) and report.stages == ()
    assert any("grain" in note for note in report.notes)


@pytest.fixture
def scunet_gives(monkeypatch):
    """The learned denoiser switched on, SCUNet replaced: scunet_gives(picture) returns it."""
    from unfilter.inverse import learned_denoise

    def give(picture: np.ndarray) -> None:
        monkeypatch.setattr(learned_denoise, "why_not", lambda: None)
        monkeypatch.setattr(learned_denoise, "denoise", lambda img: picture)

    return give


def test_grain_under_jpeg_goes_through_the_learned_denoiser(scunet_gives):
    """JPEG blurs grain past the noise detector; what SCUNet takes out of flat areas shows it."""
    clean = anime_test_image(192, 192, 3)
    noisy = grain.apply(clean, None, sigma=7 / 255, mono=False, noise_seed=3).img
    img = jpeg.apply(noisy, None, quality=70).img
    scunet_gives(clean)
    out, report = restore(img)
    assert report.stages == ("denoise",) and psnr(clean, out) > psnr(clean, img) + 3
    assert any(note.startswith("grain") and "SCUNet" in note for note in report.notes)
    assert report.find("learned_denoise").confident


def test_the_learned_denoiser_leaves_a_clean_picture_alone(scunet_gives):
    clean = anime_test_image(160, 160, 7)
    scunet_gives(np.clip(clean + np.float32(0.002), 0, 1))  # it changes next to nothing
    out, report = restore(clean)
    assert np.array_equal(out, clean) and report.stages == ()


def test_without_the_learned_denoiser_nlm_does_it_and_says_why(monkeypatch):
    from unfilter.inverse import learned_denoise

    monkeypatch.setattr(learned_denoise, "why_not", lambda: "no CUDA GPU")
    clean = anime_test_image(160, 160, 2)
    noisy = grain.apply(clean, None, sigma=8 / 255, mono=False, noise_seed=5).img
    out, report = restore(noisy)
    assert report.stages == ("denoise",) and psnr(clean, out) > psnr(clean, noisy)
    assert any("nlmeans" in note and "no CUDA GPU" in note for note in report.notes)


def test_a_learned_denoiser_that_fails_falls_back_to_nlm(monkeypatch):
    from unfilter.inverse import learned_denoise

    def broken(img):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(learned_denoise, "why_not", lambda: None)
    monkeypatch.setattr(learned_denoise, "denoise", broken)
    clean = anime_test_image(160, 160, 2)
    noisy = grain.apply(clean, None, sigma=8 / 255, mono=False, noise_seed=5).img
    out, report = restore(noisy)
    assert report.stages == ("denoise",)
    assert any("nlmeans" in note and "out of memory" in note for note in report.notes)


def test_the_learned_denoiser_changes_no_pixel_more_than_the_noise(scunet_gives):
    from unfilter.inverse import learned_denoise

    clean = anime_test_image(192, 192, 3)
    noisy = grain.apply(clean, None, sigma=6 / 255, mono=False, noise_seed=8).img
    wrong = clean.copy()
    wrong[40:48] = 0.0  # SCUNet "redrew" a band
    scunet_gives(wrong)
    out, report = restore(noisy)
    sigma = max(
        report.find("grain").params["sigma"], report.find("learned_denoise").params["removed"]
    )
    assert np.abs(out - noisy).max() <= learned_denoise.LIMIT * sigma + 1e-6


def test_the_learned_denoiser_leaves_screens_to_the_notch_stage(scunet_gives):
    """Scanlines are a pattern for the notch stage; SCUNet would smear them half away."""
    from unfilter.synth.filters import scanlines

    clean = anime_test_image(256, 256, 2)
    img = scanlines.apply(clean, None, period=5, thickness=1, strength=0.4, offset=0).img
    scunet_gives(clean)  # it would take the lines out too
    out, report = restore(img)
    assert np.array_equal(out, img) and "denoise" not in report.stages
    assert any("SCUNet" in note and "scanlines" in note for note in report.notes)
