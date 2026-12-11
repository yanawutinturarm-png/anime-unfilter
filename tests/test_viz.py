"""Contact-sheet helpers."""

import numpy as np

from unfilter.viz import LABEL_HEIGHT, contact_sheet, overlay_mask


def test_sheet_size_and_type():
    a = np.zeros((40, 80, 3), dtype=np.float32)
    b = np.ones((60, 60, 3), dtype=np.float32)
    rows = [("row one", [("a", a), ("b", b)]), ("row two", [("a", a)])]
    sheet = contact_sheet(rows, cell_height=50)
    assert sheet.dtype == np.float32
    assert sheet.shape[0] == 2 * (50 + LABEL_HEIGHT) + LABEL_HEIGHT * 2  # + row titles
    assert sheet.min() >= 0 and sheet.max() <= 1


def test_overlay_mask_tints_only_masked_pixels():
    img = np.full((4, 4, 3), 0.5, dtype=np.float32)
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True
    out = overlay_mask(img, mask, color=(1.0, 0.0, 0.0), alpha=0.5)
    assert np.allclose(out[0, 0], [0.75, 0.25, 0.25])
    assert np.allclose(out[1:, 1:], 0.5)


def test_bands_overlay_tints_band_rows_and_adds_a_strip():
    from unfilter.viz import STRIP, bands_overlay

    img = np.full((40, 50, 3), 0.5, dtype=np.float32)
    bands = [{"top": 10, "bottom": 20, "shift": 7, "channel": "r", "confidence": 0.9}]
    out = bands_overlay(img, bands, truth=bands)
    assert out.shape == (40, 50 + 2 * STRIP, 3)
    assert not np.allclose(out[12, 30:40], 0.5)  # inside the band: tinted
    assert np.allclose(out[30:, :50], 0.5, atol=1 / 255)  # outside every band: untouched
