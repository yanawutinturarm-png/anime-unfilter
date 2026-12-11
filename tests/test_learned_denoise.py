"""inverse/learned_denoise: SCUNet's fine-scale cleanup with the picture's own colours, what it
took out of flat areas, when it can run, tiles, and the one-time weights download."""

import hashlib

import cv2
import numpy as np
import pytest

from unfilter.inverse import learned_denoise
from unfilter.metrics import psnr
from unfilter.synth.filters import grain, jpeg
from unfilter.synth.samples import anime_test_image


def coarse(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), 6.0)


def fine(img: np.ndarray) -> np.ndarray:
    return img - cv2.GaussianBlur(img, (0, 0), 4.0)


def test_the_pictures_own_colours_are_kept():
    """A model that takes the grain out but also pulls every colour a little: only the grain's
    removal is taken."""
    clean = anime_test_image(192, 192, 3)
    noisy = grain.apply(clean, None, sigma=8 / 255, mono=False, noise_seed=2).img
    pulled = np.clip(clean + np.float32([0.03, -0.02, 0.01]), 0, 1)
    out = learned_denoise.keep_colours(noisy, pulled)
    assert np.abs(coarse(pulled) - coarse(clean)).mean() > 0.015  # the model's pull is there
    assert np.abs(coarse(out) - coarse(clean)).mean() < 0.004  # gone: the picture's colours
    assert fine(out - clean).std() < 0.3 * fine(noisy - clean).std()  # and so is the grain


def test_removed_level_is_the_grain_taken_out_of_flat_areas():
    clean = anime_test_image(192, 192, 4)
    noisy = grain.apply(clean, None, sigma=6 / 255, mono=False, noise_seed=1).img
    assert 4.5 / 255 < learned_denoise.removed_level(noisy, clean) < 6.5 / 255
    assert learned_denoise.removed_level(clean, clean) < 0.2 / 255


def test_nothing_changes_by_more_than_the_noise_could():
    """A model that also redraws an edge: no pixel moves more than LIMIT sigma."""
    clean = anime_test_image(160, 160, 8)
    sigma = 4 / 255
    noisy = grain.apply(clean, None, sigma=sigma, mono=False, noise_seed=6).img
    redrawn = clean.copy()
    redrawn[60:70] = 1.0 - redrawn[60:70]  # a band the model got very wrong
    out = learned_denoise.within_noise(noisy, redrawn, sigma)
    assert np.abs(out - noisy).max() <= learned_denoise.LIMIT * sigma + 1e-6
    assert fine(out - clean)[80:].std() < 0.5 * fine(noisy - clean)[80:].std()  # grain still out


def test_tiles_join_without_a_trace():
    """A pixel-by-pixel model gives exactly the same picture in tiles as in one go."""
    img = anime_test_image(300, 500, 5)
    whole = img**2
    tiled = learned_denoise.tiled(img, lambda part: part**2, tile=128, overlap=16)
    assert tiled.shape == img.shape and np.abs(tiled - whole).max() < 1e-5


def test_why_not_says_how_to_turn_it_on(monkeypatch, tmp_path):
    monkeypatch.delenv("UNFILTER_LEARNED", raising=False)
    monkeypatch.setattr(learned_denoise, "WEIGHTS", tmp_path / "missing.pth")
    monkeypatch.setattr(learned_denoise, "_has", lambda module: module != "spandrel")
    assert "uv sync --extra gpu" in learned_denoise.why_not()
    monkeypatch.setattr(learned_denoise, "_has", lambda module: True)
    monkeypatch.setattr(learned_denoise, "_cuda", lambda: False)
    assert "CUDA" in learned_denoise.why_not()
    monkeypatch.setattr(learned_denoise, "_cuda", lambda: True)
    assert "unfilter fetch-model" in learned_denoise.why_not()
    monkeypatch.setenv("UNFILTER_LEARNED", "off")
    assert "UNFILTER_LEARNED" in learned_denoise.why_not()


def test_denoise_refuses_when_it_cannot_run(monkeypatch):
    monkeypatch.setattr(learned_denoise, "why_not", lambda: "no CUDA GPU")
    with pytest.raises(learned_denoise.Unavailable, match="no CUDA GPU"):
        learned_denoise.denoise(anime_test_image(64, 64, 1))


def test_fetch_keeps_only_the_file_with_the_pinned_hash(monkeypatch, tmp_path):
    payload = b"not really weights"
    monkeypatch.setattr(learned_denoise, "_download", lambda url, dest: dest.write_bytes(payload))
    target = tmp_path / "models" / "w.pth"
    good = hashlib.sha256(payload).hexdigest()
    assert learned_denoise.fetch(target, sha256=good) == target
    assert target.read_bytes() == payload
    target.unlink()
    with pytest.raises(learned_denoise.FetchError, match="sha256"):
        learned_denoise.fetch(target, sha256="0" * 64)
    assert not target.exists() and not list(target.parent.iterdir())


@pytest.mark.gpu
def test_scunet_takes_out_grain_that_jpeg_has_blurred():
    if learned_denoise.why_not() is not None:
        pytest.skip(learned_denoise.why_not())
    clean = anime_test_image(256, 256, 6)
    noisy = grain.apply(clean, None, sigma=10 / 255, mono=False, noise_seed=4).img
    img = jpeg.apply(noisy, None, quality=75).img
    out = learned_denoise.denoise(img)
    assert psnr(clean, out) > psnr(clean, img) + 4
    assert learned_denoise.removed_level(img, out) > 3 / 255
