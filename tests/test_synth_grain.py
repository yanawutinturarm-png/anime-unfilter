"""grain: gaussian noise, colour or monochrome."""

import numpy as np

from unfilter.synth.filters import FILTERS, grain

FLAT = np.full((200, 200, 3), 0.5, dtype=np.float32)


def test_registered():
    assert FILTERS["grain"] is grain


def test_noise_level_and_mean():
    out = grain.apply(FLAT, np.random.default_rng(0), sigma=0.05, mono=False, noise_seed=7)
    noise = out.img - FLAT
    assert abs(noise.mean()) < 0.003
    assert abs(noise.std() - 0.05) < 0.003
    assert not np.allclose(noise[..., 0], noise[..., 1])  # colour grain: channels differ


def test_mono_grain_is_the_same_in_every_channel():
    out = grain.apply(FLAT, np.random.default_rng(0), sigma=0.03, mono=True, noise_seed=7)
    assert np.allclose(out.img[..., 0], out.img[..., 1])
    assert np.allclose(out.img[..., 1], out.img[..., 2])


def test_noise_comes_from_the_params_not_the_rng():
    a = grain.apply(FLAT, np.random.default_rng(1), sigma=0.04, mono=False, noise_seed=3)
    b = grain.apply(FLAT, np.random.default_rng(2), sigma=0.04, mono=False, noise_seed=3)
    assert np.array_equal(a.img, b.img)
