"""Edge-preserving denoise; runs first so grain does not bias later fits.

SCUNet first, when it can run here (inverse/learned_denoise: spandrel + CUDA + the weights): it
also removes grain that JPEG has blurred past the noise detector. Its result is kept when the
detector saw confident grain, or when what it took out of flat areas (fine scale) is grain
strength by the detector's own scale: REMOVED = 2.5 / 255, where detect/noise's confidence
reaches CONFIDENT (clean crops: p90 1.5 / 255; grain, grain + JPEG: median 7.7 / 5.2 / 255),
and no pixel then moves more than 3 noise sigmas (learned_denoise.within_noise). Not on a
picture with a confident screen or scanlines (detect/fft_peaks): SCUNet smears them half away
(sample 3's halftone: 53% -> 41% of the picture), and they are the notch stage's to undo, an AM
screen only when the owner allows it. Otherwise, or if it fails, non-local means as below, and
the note says why.

Non-local means (Buades et al. 2005): each pixel becomes a weighted mean of the pixels in a
21 x 21 window whose 7 x 7 neighbourhoods look like its own; the weight falls off with the
patch difference over h. Line art repeats along its own length, so it averages with itself
and stays sharp, while grain never repeats and averages away. h follows the measured noise
(detect/noise): strength(sigma) x sigma for brightness, the same factor for colour. BM3D is
used instead when the `bm3d` package happens to be installed (it is not a dependency).

Stage: (img, report) -> (img, report). Low-confidence grain is only noted.
"""

import importlib.util

import cv2
import numpy as np

from unfilter.detect import fft_peaks, noise
from unfilter.inverse import learned_denoise
from unfilter.io import to_uint8
from unfilter.report import CONFIDENT, Detection, FilterReport

# h = strength x sigma (8-bit units), the strength growing with the grain: on real crops
# faint grain sits on the frame's own fine texture and h = 1.6 sigma wiped some of it
# (4.9/255: -1.6 dB, at 1.0: +0.3), strong grain wants more (fixtures: 1.6 best, +7.8 dB).
# Line art kept >= 97% of its depth for any strength 0.8-2.5.
# Ramp swept on 20 fixtures + 40 real crops: 3 -> 6 / 255 kept every gain positive (real
# min +0.6 dB, median +4.6) and fixtures >= 6.3 dB for grain >= 5 / 255.
WEAK, STRONG = 1.0, 1.6
WEAK_SIGMA, STRONG_SIGMA = 3 / 255, 6 / 255
TEMPLATE, SEARCH = 7, 21  # px: patch compared, window searched (OpenCV's defaults)
# SCUNet's result counts as grain removed from this much (fine-scale RMS over flat areas): the
# level at which detect/noise's confidence reaches CONFIDENT
REMOVED = noise.CLEAN_LEVEL + CONFIDENT * (noise.FULL_LEVEL - noise.CLEAN_LEVEL)


def method() -> str:
    return "bm3d" if importlib.util.find_spec("bm3d") else "nlmeans"


def strength(sigma: float) -> float:
    """h / sigma: WEAK up to WEAK_SIGMA, STRONG from STRONG_SIGMA, linear in between."""
    return float(np.interp(sigma, [WEAK_SIGMA, STRONG_SIGMA], [WEAK, STRONG]))


def denoise_image(img: np.ndarray, sigma_luma: float, sigma_chroma: float) -> np.ndarray:
    """The picture with grain of these strengths (Lab L and a/b, 0..1 units) removed."""
    if method() == "bm3d":
        import bm3d  # optional

        sigma = float(np.hypot(sigma_luma, sigma_chroma) / np.sqrt(2))
        return np.clip(bm3d.bm3d_rgb(img, sigma), 0.0, 1.0).astype(np.float32)
    h = strength(sigma_luma) * sigma_luma * 255.0
    h_colour = strength(sigma_luma) * sigma_chroma * 255.0
    out = cv2.fastNlMeansDenoisingColored(to_uint8(img), None, h, h_colour, TEMPLATE, SEARCH)
    return out.astype(np.float32) / 255.0


def _screens(img: np.ndarray) -> list[str]:
    """Kinds of periodic overlay detect/fft_peaks is confident about (2-4 s, so only asked
    when SCUNet's result would otherwise be kept)."""
    found = fft_peaks.detect(img)
    found = found if isinstance(found, list) else [] if found is None else [found]
    return sorted({d.type for d in found if d.confident})


def _learned(img: np.ndarray, report: FilterReport, detection: Detection | None):
    """SCUNet's result and report; None when what it took out is not grain; a string (why)
    when it is not used anyway."""
    out = learned_denoise.denoise(img)
    level = learned_denoise.removed_level(img, out)  # NaN: no flat area to tell by
    seen = detection is not None and detection.confident
    measured = bool(np.isfinite(level))
    if not seen and not (measured and level >= REMOVED):
        return None
    screens = _screens(img)
    if screens:
        return (
            f"not used: the picture has {' and '.join(screens)} (the notch stage's to undo; "
            "SCUNet would smear them)"
        )
    # what noise could have done is the limit: the detector's level or what SCUNet took out
    sigma = max(
        detection.params["sigma"] if detection is not None else 0.0, level if measured else 0.0
    )
    out = learned_denoise.within_noise(img, out, sigma)
    if seen:
        what = f"noise {detection.params['sigma'] * 255:.1f}/255"
    else:
        what = "grain the noise detector missed (JPEG blurs it)"
    taken = f"{level * 255:.1f}/255 taken out of flat areas" if measured else "no flat area"
    note = f"grain: {what} removed (SCUNet; {taken})"
    # confidence on the detector's own scale, as if `level` were the noise it measured
    scale = (level - noise.CLEAN_LEVEL) / (noise.FULL_LEVEL - noise.CLEAN_LEVEL) if measured else 1
    confidence = max(float(np.clip(scale, 0, 1)), CONFIDENT if seen else 0.0)
    params = {"removed": round(level, 5) if measured else None, "model": "SCUNet"}
    found = Detection("learned_denoise", params, confidence)
    return out, report.with_detection(found).with_note(note).with_stage("denoise")


def apply(img: np.ndarray, report: FilterReport) -> tuple[np.ndarray, FilterReport]:
    detection = report.find("grain")
    reason = learned_denoise.why_not()
    scunet = None if reason is None else f"off: {reason}"  # how SCUNet fared, for the note
    if reason is None:
        try:
            kept = _learned(img, report, detection)
        except Exception as exc:  # out of GPU memory, a driver error: NLM still works
            scunet = f"failed: {exc}"
        else:
            if isinstance(kept, str):
                scunet = kept
            elif kept is not None:
                return kept
    if detection is None:
        if scunet is not None and scunet.startswith("not used"):
            return img, report.with_note(f"grain: SCUNet {scunet}")
        return img, report
    sigma = detection.params["sigma"] * 255
    if not detection.confident:
        note = (
            f"grain: possible noise ({sigma:.1f}/255) but confidence "
            f"{detection.confidence:.2f} < {CONFIDENT}; not removed"
        )
        if scunet is not None and scunet.startswith("not used"):
            note += f" (SCUNet {scunet})"
        return img, report.with_note(note)
    out = denoise_image(img, detection.params["sigma_luma"], detection.params["sigma_chroma"])
    how = method() + (f"; SCUNet {scunet}" if scunet else "")
    note = f"grain: noise {sigma:.1f}/255 removed ({how})"
    return out, report.with_note(note).with_stage("denoise")
