"""Shift the R and B channels back onto G (inverse of rgb_split).

Stage: (img, report) -> (img, report). Uses the most confident "rgb_split" detection; a
low-confidence one is not applied, only noted. The thin strip that a shifted-back channel
would need from outside the frame is added to the report's lost_info_mask.
"""

import numpy as np

from unfilter.geometry import edge_strip, shift_channel
from unfilter.report import CONFIDENT, FilterReport


def apply(img: np.ndarray, report: FilterReport) -> tuple[np.ndarray, FilterReport]:
    detection = report.find("rgb_split")
    if detection is None:
        return img, report
    if not detection.confident:
        note = (
            f"rgb_split: possible shift {detection.params} but confidence "
            f"{detection.confidence:.2f} < {CONFIDENT}; not corrected"
        )
        return img, report.with_note(note)
    out = img.astype(np.float32, copy=True)
    lost = np.zeros(img.shape[:2], dtype=bool)
    for channel, key in ((0, "shift_r"), (2, "shift_b")):
        dx, dy = detection.params[key]
        if dx == 0 and dy == 0:
            continue
        out[..., channel] = shift_channel(img[..., channel], -dx, -dy)  # move it back
        lost |= edge_strip(img.shape[:2], -dx, -dy)
    restored = np.clip(out, 0.0, 1.0).astype(np.float32)
    return restored, report.with_lost(lost).with_stage("align")
