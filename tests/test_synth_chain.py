"""Filter chains: random_chain for benchmarks/training, apply_chain to replay."""

import json

import numpy as np
from conftest import make_clean_image

from unfilter.synth.base import box_slices
from unfilter.synth.chain import ChainResult, apply_chain, random_chain
from unfilter.synth.filters import FILTERS


def test_random_chain_has_1_to_5_distinct_steps():
    img = make_clean_image(48, 64)
    lengths = set()
    for seed in range(25):
        result = random_chain(img, np.random.default_rng(seed))
        names = [s["filter"] for s in result.steps]
        assert 1 <= len(names) <= 5 and len(set(names)) == len(names)
        assert all(name in FILTERS for name in names)
        lengths.add(len(names))
    assert lengths == {1, 2, 3, 4, 5}


def test_replay_from_json_is_exact():
    img = make_clean_image(48, 64)
    first = random_chain(img, np.random.default_rng(7), n=4)
    steps = json.loads(json.dumps(first.steps))
    again = apply_chain(img, steps)
    assert np.array_equal(first.img, again.img)
    assert np.array_equal(first.lost_mask, again.lost_mask)


def test_output_contract_and_determinism():
    img = make_clean_image(48, 64)
    a = random_chain(img, np.random.default_rng(3))
    b = random_chain(img, np.random.default_rng(3))
    assert isinstance(a, ChainResult) and a.steps == b.steps and np.array_equal(a.img, b.img)
    assert a.img.dtype == np.float32 and a.img.shape == img.shape
    assert a.img.min() >= 0 and a.img.max() <= 1


def test_order_is_kept_and_losses_add_up():
    img = make_clean_image(48, 64)
    box = [0.0, 0.0, 0.5, 0.5]
    steps = [
        {"filter": "grayscale_region", "params": {"box": box}},
        {"filter": "invert", "params": {"box": None}},
    ]
    result = apply_chain(img, steps)
    rows, cols = box_slices(box, img.shape)
    assert np.allclose(result.img[rows, cols, 0], result.img[rows, cols, 1])  # gray, inverted
    assert np.allclose(result.img[-1, -1], 1 - img[-1, -1], atol=1e-6)
    assert (
        result.lost_mask[rows, cols].all()
        and result.lost_mask.sum() == result.lost_mask[rows, cols].size
    )


def test_n_and_pool_are_respected():
    img = make_clean_image(48, 64)
    result = random_chain(img, np.random.default_rng(0), n=2, pool=["grain", "invert", "hue_shift"])
    assert len(result.steps) == 2
    assert {s["filter"] for s in result.steps} <= {"grain", "invert", "hue_shift"}
