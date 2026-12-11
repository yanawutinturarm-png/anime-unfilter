"""R-vs-G and B-vs-G misalignment by phase correlation (rgb_split / chromatic aberration).

Phase correlation: in the Fourier domain a shift is a phase ramp, so normalising the cross
spectrum to unit magnitude leaves one sharp peak at the shift. We correlate EDGE maps
(gradient magnitude), not raw channels: in saturated anime colours an edge can rise in R
while it falls in G (red hair on a cyan sky), which made raw correlation lock onto a wrong
peak (one crop 97 px off). Edge strength is positive in every channel.

Both edge maps are faded to 0 near the border first (Tukey window). Phase correlation treats
the picture as tiled, so the frame edge is a seam that stays put in every channel; on dark or
motion-blurred crops it outvoted the real edges and snapped the shift to 0 (6.3 px off).

Confidence = how clearly the peak beats the rest of the correlation surface (peak-to-sidelobe
ratio, PSR). Calibrated on 600 shifts of real Edgerunners crops: correct estimates have
PSR >= 52 (1st percentile); the one estimate > 1 px off had PSR 36. PSR 20 -> confidence 0,
PSR 60 -> 1.
"""

import numpy as np
from scipy import ndimage
from skimage.filters import window
from skimage.registration import phase_cross_correlation

from unfilter.report import Detection

UPSAMPLE = 10  # sub-pixel refinement: 1/10 px steps
MIN_SHIFT = 0.25  # px; below this in both channels there is no split worth undoing
PSR_ZERO, PSR_FULL = 20.0, 60.0  # PSR mapped linearly to confidence 0..1
SIDELOBE_EXCLUDE = 5  # px around the peak left out of the sidelobe statistics
BORDER_TAPER = 0.3  # Tukey window: the outer 15% on each side fades to 0


def edge_map(channel: np.ndarray) -> np.ndarray:
    return np.hypot(ndimage.sobel(channel, axis=0), ndimage.sobel(channel, axis=1))


def peak_to_sidelobe(reference: np.ndarray, moving: np.ndarray) -> float:
    """(peak - mean of the rest) / std of the rest, on the phase-correlation surface."""
    cross = np.fft.fft2(reference) * np.conj(np.fft.fft2(moving))
    surface = np.real(np.fft.ifft2(cross / (np.abs(cross) + 1e-12)))
    py, px = np.unravel_index(np.argmax(surface), surface.shape)
    k = SIDELOBE_EXCLUDE
    centred = np.roll(surface, (k - py, k - px), axis=(0, 1)).astype(np.float64)
    centred[: 2 * k + 1, : 2 * k + 1] = np.nan  # drop the peak's neighbourhood
    spread = np.nanstd(centred)
    if not np.isfinite(spread) or spread == 0.0:
        return 0.0
    return float((surface[py, px] - np.nanmean(centred)) / spread)


def _confidence(psr: float) -> float:
    return float(np.clip((psr - PSR_ZERO) / (PSR_FULL - PSR_ZERO), 0.0, 1.0))


def estimate(reference: np.ndarray, moving: np.ndarray) -> tuple[float, float, float]:
    """(dx, dy, psr): how far `moving` was shifted relative to `reference` (+x right, +y down)."""
    if moving.std() == 0.0 or reference.std() == 0.0:
        return 0.0, 0.0, 0.0  # a featureless channel has nothing to align on
    taper = window(("tukey", BORDER_TAPER), reference.shape)
    reference, moving = reference * taper, moving * taper
    shift = phase_cross_correlation(
        reference, moving, upsample_factor=UPSAMPLE, normalization="phase"
    )[0]
    # skimage returns the shift that registers `moving` onto `reference`: the opposite sign.
    return float(-shift[1]), float(-shift[0]), peak_to_sidelobe(reference, moving)


def detect(img: np.ndarray) -> Detection | None:
    """rgb_split Detection with params {"shift_r": [dx, dy], "shift_b": [dx, dy]}.

    None when both channels sit on green (no split). A Detection with low confidence when
    the picture has too little structure to tell (stages then only add a note).
    """
    green = edge_map(img[..., 1])
    params, confidences, largest = {}, [], 0.0
    for channel, key in ((0, "shift_r"), (2, "shift_b")):
        dx, dy, psr = estimate(green, edge_map(img[..., channel]))
        params[key] = [round(dx, 2), round(dy, 2)]
        confidences.append(_confidence(psr))
        largest = max(largest, abs(dx), abs(dy))
    confidence = min(confidences)  # the weaker channel decides
    detection = Detection("rgb_split", params, confidence)
    if detection.confident and largest < MIN_SHIFT:
        return None
    return detection
