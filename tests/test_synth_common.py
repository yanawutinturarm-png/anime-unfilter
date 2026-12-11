"""The contract every synthetic filter keeps (runs for each one in FILTERS)."""

import json

import numpy as np
import pytest
from conftest import make_clean_image

from unfilter.synth.filters import FILTERS

BORDER = 10  # px: a non-lossy filter may only lose a strip this wide at the image edge


@pytest.fixture(params=sorted(FILTERS))
def name(request):
    return request.param


@pytest.fixture
def img():
    """Synthetic frame plus black line art and a white highlight, like a real anime frame
    (filters such as levels only lose information at the extremes)."""
    img = make_clean_image(64, 96)
    img[::16, :] = 0.0
    img[:, ::24] = 0.0
    img[40:48, 60:80] = 1.0
    return img


def run(name, img, seed, **params):
    return FILTERS[name].apply(img, np.random.default_rng(seed), **params)


def test_same_seed_same_result(name, img):
    a, b = run(name, img, 3), run(name, img, 3)
    assert a.params == b.params
    assert np.array_equal(a.img, b.img)
    assert np.array_equal(a.lost_mask, b.lost_mask)


def test_seeds_change_the_params(name, img):
    assert len({json.dumps(run(name, img, seed).params) for seed in range(6)}) > 1


def test_output_contract(name, img):
    before = img.copy()
    result = run(name, img, 0)
    assert result.img.dtype == np.float32
    assert result.img.shape == img.shape
    assert result.img.min() >= 0.0 and result.img.max() <= 1.0
    assert result.lost_mask.dtype == bool
    assert result.lost_mask.shape == img.shape[:2]
    assert np.array_equal(img, before)  # the input is never modified


def test_params_replay_exactly(name, img):
    """params are the whole story: JSON round-trip + any rng reproduces the same output."""
    first = run(name, img, 1)
    params = json.loads(json.dumps(first.params))
    again = run(name, img, 999, **params)
    assert np.array_equal(first.img, again.img)
    assert np.array_equal(first.lost_mask, again.lost_mask)


def test_lost_mask_only_for_lossy_filters(name, img):
    masks = [run(name, img, seed).lost_mask for seed in range(10)]
    if FILTERS[name].LOSSY:
        assert any(mask.any() for mask in masks), "a lossy filter never reported a loss"
    else:
        for mask in masks:
            assert not mask[BORDER:-BORDER, BORDER:-BORDER].any()
