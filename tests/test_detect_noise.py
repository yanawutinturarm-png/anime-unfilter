"""detect/noise: how much grain is on a picture, in brightness and in colour."""

import json

import pytest

from unfilter.detect import noise
from unfilter.synth.filters import grain
from unfilter.synth.samples import anime_test_image


@pytest.mark.parametrize("seed", range(5))
def test_clean_picture_has_no_confident_grain(seed):
    detection = noise.detect(anime_test_image(256, 256, seed))
    assert detection is None or not detection.confident


@pytest.mark.parametrize("sigma", [0.015, 0.03, 0.05])
@pytest.mark.parametrize("mono", [True, False])
def test_grain_level_is_measured(sigma, mono):
    clean = anime_test_image(256, 256, 7)
    noisy = grain.apply(clean, None, sigma=sigma, mono=mono, noise_seed=1).img
    detection = noise.detect(noisy)
    assert detection is not None and detection.confident
    assert abs(detection.params["sigma"] - sigma) < 0.25 * sigma


def test_mono_grain_has_little_colour_noise():
    clean = anime_test_image(256, 256, 8)
    mono = noise.detect(grain.apply(clean, None, sigma=0.04, mono=True, noise_seed=2).img)
    colour = noise.detect(grain.apply(clean, None, sigma=0.04, mono=False, noise_seed=2).img)
    assert mono.params["sigma_chroma"] < 0.5 * colour.params["sigma_chroma"]


def test_detection_is_json_safe():
    clean = anime_test_image(128, 128, 9)
    detection = noise.detect(grain.apply(clean, None, sigma=0.03, mono=False, noise_seed=3).img)
    json.dumps(detection.to_dict())
