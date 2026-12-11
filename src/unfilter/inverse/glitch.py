"""Slide glitch bands back (inverse of glitch_bars).

detect/glitch_rows gives each band's rows, shift and channel; every row is rolled back by
the sum of the confident bands over it (overlapping bands add up). What a band left behind
when it slid:
  wrap  - the part that slid out came back on the other side: rolling back restores it all;
  smear / black - the strip was filled with the edge pixel or with zeros: nothing of the
    picture is there. After rolling back it lies on the band's far side and goes into
    lost_info_mask.
A filled strip is flat along each row (one value per row); a wrapped one holds picture. A
band whose entry strip is flat on nearly all its rows is taken as filled (a wrapped strip
of flat sky is flat too: marking it lost only lets the fill stage redraw the sky; at half
the rows, a third of the wrapped strips of the fixtures went lost).

Stage: (img, report) -> (img, report). Bands below CONFIDENT are not moved, only noted.
"""

import numpy as np

from unfilter.detect import glitch_rows
from unfilter.report import CONFIDENT, FilterReport

FLAT = 2 / 255  # spread (std) along a row of the strip at or below which it holds no picture
FILLED_SHARE = 0.9  # of the band's rows flat: the band was filled, not wrapped


def _channels(band: dict) -> list[int]:
    return [0, 1, 2] if band["channel"] == "all" else [glitch_rows.CHANNELS.index(band["channel"])]


def _strip(width: int, shift: int) -> slice:
    """Columns a band moved by `shift` left behind (in the glitched picture)."""
    return slice(0, shift) if shift > 0 else slice(width + shift, width)


def filled(img: np.ndarray, band: dict) -> bool:
    """True when the strip this band left behind was filled (smear / black), not wrapped."""
    strip = _strip(img.shape[1], band["shift"])
    part = img[band["top"] : band["bottom"], strip][..., _channels(band)]
    flat = (part.std(axis=1) <= FLAT).all(axis=-1)  # std: JPEG ringing spikes a range
    return bool(flat.mean() >= FILLED_SHARE)


def _describe(band: dict) -> str:
    return f"rows {band['top']}-{band['bottom']} {band['shift']:+d} px ({band['channel']})"


def apply(img: np.ndarray, report: FilterReport) -> tuple[np.ndarray, FilterReport]:
    detection = report.find("glitch_bars")
    if detection is None:
        return img, report
    bands = detection.params["bands"]
    sure = [b for b in bands if b["confidence"] >= CONFIDENT]
    unsure = [b for b in bands if b["confidence"] < CONFIDENT]
    if unsure:
        listed = ", ".join(_describe(b) for b in unsure)
        report = report.with_note(
            f"glitch: {len(unsure)} possible band(s) with confidence < {CONFIDENT} "
            f"not moved: {listed}"
        )
    if not sure:
        return img, report
    height, width = img.shape[:2]
    shifts = glitch_rows.offsets(detection, height, confident_only=True)
    out = img.astype(np.float32, copy=True)
    for row, c in zip(*np.nonzero(shifts), strict=True):
        out[row, :, c] = np.roll(img[row, :, c], -shifts[row, c])
    lost = np.zeros((height, width), dtype=bool)
    for band in sure:
        if not filled(img, band):
            continue
        rows = range(band["top"], band["bottom"])
        channel = _channels(band)[0]
        for row in rows:  # the strip, carried along as its row rolls back
            mask = np.zeros(width, dtype=bool)
            mask[_strip(width, band["shift"])] = True
            lost[row] |= np.roll(mask, -shifts[row, channel])
    note = f"glitch: {len(sure)} band(s) slid back: " + ", ".join(_describe(b) for b in sure)
    return out, report.with_lost(lost).with_note(note).with_stage("glitch")
