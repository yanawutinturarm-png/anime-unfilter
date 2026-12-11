"""Grain / noise level, in brightness and in colour (the denoiser's two strengths).

estimate_sigma (wavelet "MAD", Donoho 1995): the finest diagonal wavelet coefficients of a
picture are mostly noise, so their median absolute value / 0.6745 is the noise's standard
deviation. Anime frames are flat areas and sharp lines: a clean one measures 0-1 / 255.

Measured again in OpenCV's 8-bit Lab, the space fastNlMeansDenoisingColored works in: L is
brightness, a and b colour. Mono grain lives in L only; colour grain shows in a and b too.
"""

import cv2
import numpy as np
from skimage.restoration import estimate_sigma

from unfilter.io import to_uint8
from unfilter.report import Detection

CLEAN_LEVEL = 1.5 / 255  # at or below: no grain worth a note (clean crops: p95 0.7, max 2.2)
FULL_LEVEL = 3.5 / 255  # confidence 0 at CLEAN_LEVEL, 1 here


def levels(img: np.ndarray) -> tuple[float, float, float]:
    """(mean noise std over R, G, B; std in Lab L; largest std of Lab a, b), 0..1 units."""
    rgb = estimate_sigma(img, channel_axis=-1, average_sigmas=False)
    lab = cv2.cvtColor(to_uint8(img), cv2.COLOR_RGB2LAB).astype(np.float64) / 255.0
    luma, a, b = estimate_sigma(lab, channel_axis=-1, average_sigmas=False)
    return float(np.mean(rgb)), float(luma), float(max(a, b))


def detect(img: np.ndarray) -> Detection | None:
    """A "grain" Detection, or None when the picture is as clean as a clean frame."""
    sigma, luma, chroma = levels(img)
    if sigma <= CLEAN_LEVEL:
        return None
    confidence = float(np.clip((sigma - CLEAN_LEVEL) / (FULL_LEVEL - CLEAN_LEVEL), 0, 1))
    params = {
        "sigma": round(sigma, 5),
        "sigma_luma": round(luma, 5),
        "sigma_chroma": round(chroma, 5),
    }
    return Detection("grain", params, confidence)
