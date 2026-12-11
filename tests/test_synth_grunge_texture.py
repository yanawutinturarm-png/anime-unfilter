"""grunge_texture: procedural blotches + cracks multiplied over the picture."""

import numpy as np
from conftest import make_clean_image

from unfilter.synth.filters import FILTERS, grunge_texture

RNG = np.random.default_rng(0)
PARAMS = {
    "texture_seed": 5,
    "scale": 32.0,
    "coverage": 0.4,
    "cracks": 6,
    "strength": 1.0,
    "color": [0.0, 0.0, 0.0],
}


def test_registered():
    assert FILTERS["grunge_texture"] is grunge_texture


def test_zero_strength_is_identity():
    img = make_clean_image(64, 96)
    out = grunge_texture.apply(img, RNG, **(PARAMS | {"strength": 0.0}))
    assert np.allclose(out.img, img) and not out.lost_mask.any()


def test_texture_covers_about_the_requested_share_and_darkens():
    texture = grunge_texture.texture(
        (128, 192), **{k: PARAMS[k] for k in grunge_texture.SHAPE_KEYS}
    )
    assert 0.25 < (texture > 0.05).mean() < 0.65
    img = make_clean_image(128, 192)
    out = grunge_texture.apply(img, RNG, **PARAMS)
    assert out.img.mean() < img.mean()
    assert out.lost_mask.any()  # black cracks at full strength leave nothing of the original
