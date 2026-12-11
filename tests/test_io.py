"""Image loading: always float32 RGB in [0, 1], shape (H, W, 3), upright."""

import numpy as np
from PIL import Image

from unfilter.io import load_image, save_png, to_uint8


def test_png_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 1, size=(12, 20, 3)).astype(np.float32)
    save_png(img, tmp_path / "a.png")
    back = load_image(tmp_path / "a.png")
    assert back.dtype == np.float32
    assert back.shape == (12, 20, 3)
    assert np.abs(back - img).max() <= 0.5 / 255 + 1e-6  # only 8-bit rounding


def test_transparent_pixels_become_white(tmp_path):
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[..., 0] = 255  # red ...
    rgba[0, 0, 3] = 0  # ... except one fully transparent pixel
    rgba[1:, :, 3] = 255
    rgba[0, 1:, 3] = 255
    Image.fromarray(rgba, "RGBA").save(tmp_path / "a.png")
    img = load_image(tmp_path / "a.png")
    assert np.allclose(img[0, 0], 1.0)
    assert np.allclose(img[2, 2], [1.0, 0.0, 0.0])


def test_grayscale_becomes_three_channels(tmp_path):
    Image.fromarray(np.full((5, 6), 128, dtype=np.uint8), "L").save(tmp_path / "g.png")
    img = load_image(tmp_path / "g.png")
    assert img.shape == (5, 6, 3)
    assert np.allclose(img, 128 / 255)


def test_exif_rotation_is_applied(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 degrees clockwise to display
    Image.new("RGB", (20, 10), "blue").save(tmp_path / "r.jpg", exif=exif)
    assert load_image(tmp_path / "r.jpg").shape == (20, 10, 3)


def test_to_uint8_rounds_and_clips():
    out = to_uint8(np.array([[[-0.1, 0.5, 1.2]]], dtype=np.float32))
    assert out.dtype == np.uint8
    assert out.tolist() == [[[0, 128, 255]]]


def test_restored_png_says_so(tmp_path):
    import json

    from unfilter.io import save_restored

    img = np.full((6, 8, 3), 0.5, dtype=np.float32)
    models = ["SCUNet (denoise)"]
    save_restored(img, tmp_path / "r.png", stages=["blocks"], ai_regions=[], models=models)
    with Image.open(tmp_path / "r.png") as im:
        text = dict(im.text)
    assert text["unfilter:restored"] == "true"
    assert json.loads(text["unfilter:ai_generated"]) == []
    assert json.loads(text["unfilter:stages"]) == ["blocks"]
    assert json.loads(text["unfilter:models"]) == ["SCUNet (denoise)"]  # learned, not generative
    assert np.abs(load_image(tmp_path / "r.png") - img).max() <= 0.5 / 255 + 1e-6
