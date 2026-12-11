"""am_halftone: a colour screen whose dots grow with the ink each channel needs."""

import numpy as np

from unfilter.synth.filters import FILTERS, am_halftone

BASE = {"period": 8.0, "angle": 30.0, "aspect": 1.0, "opacity": 1.0, "region": None}


def flat(value: float, size: int = 128) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.float32)


def test_registered_and_lossy():
    assert FILTERS["am_halftone"] is am_halftone and am_halftone.LOSSY


def test_cells_average_back_to_the_value():
    # ink coverage = 1 - value, so paper + ink averaged over the cells gives the value back
    for value in (0.2, 0.5, 0.8):
        out = am_halftone.apply(flat(value), np.random.default_rng(0), **BASE).img
        assert abs(out.mean() - value) < 0.02, value


def test_dots_grow_with_darkness():
    light = am_halftone.apply(flat(0.85), np.random.default_rng(0), **BASE).img
    dark = am_halftone.apply(flat(0.35), np.random.default_rng(0), **BASE).img
    assert (dark < 0.5).mean() > (light < 0.5).mean() + 0.3
    # a screen is ink or paper; in-between values only on the ~1 px dot edges
    assert np.mean((light > 0.1) & (light < 0.9)) < 0.4


def test_each_channel_gets_its_own_ink():
    img = np.zeros((96, 96, 3), dtype=np.float32)
    img[..., 0], img[..., 1], img[..., 2] = 0.9, 0.5, 0.1  # little red ink, much blue ink
    out = am_halftone.apply(img, np.random.default_rng(0), **BASE).img
    ink = (out < 0.5).mean(axis=(0, 1))
    assert ink[0] < ink[1] < ink[2]


def first_order_peaks(img: np.ndarray, count: int = 4) -> np.ndarray:
    luma = img.mean(axis=-1)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(luma - luma.mean())))
    h, w = spectrum.shape
    spectrum[h // 2 - 3 : h // 2 + 4, w // 2 - 3 : w // 2 + 4] = 0
    order = np.argsort(spectrum.ravel())[::-1][:count]
    ys, xs = np.unravel_index(order, spectrum.shape)
    return np.stack([(xs - w // 2) / w, (ys - h // 2) / h], axis=1)


def test_aspect_turns_the_square_screen_oblique():
    params = dict(BASE, angle=45.0, aspect=1.4)
    out = am_halftone.apply(flat(0.5, 256), np.random.default_rng(0), **params).img
    a, b = [p for p in first_order_peaks(out) if p[1] > 0 or (p[1] == 0 and p[0] > 0)][:2]
    angle = np.degrees(np.arccos(abs(a @ b) / (np.hypot(*a) * np.hypot(*b))))
    assert abs(angle - 90.0) > 15.0  # a square screen would give 90 degrees


def test_region_limits_the_screen_and_is_reported_lost():
    img = flat(0.5)
    params = dict(BASE, region=[0.25, 0.25, 0.75, 0.75])
    result = am_halftone.apply(img, np.random.default_rng(0), **params)
    assert np.array_equal(result.img[:20], img[:20])  # well outside the box: untouched
    assert result.lost_mask[64, 64] and not result.lost_mask[5, 5]
