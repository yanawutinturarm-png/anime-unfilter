"""Remove periodic overlays (scanlines, halftone screens) found by detect/fft_peaks.

Main method, "fold". Both overlays MULTIPLY the picture by a pattern g that repeats on a known
lattice. Every pixel has a position inside its lattice cell (its "phase"). Pixels with the same
phase got the same g, while the picture under them varies; so the median of
pixel / blurred-picture over all pixels of one phase is g at that phase. That gives g at every
pixel, and dividing by it undoes the overlay. Nothing is cut out of the spectrum, so there is
no ringing next to line art.

A Gaussian FFT notch alone (the original plan) removes the peaks but not the copies of the
picture that the multiplication spreads around each peak: on the synthetic fixtures it stayed
around SSIM 0.76 (halftone) / 0.87 (scanlines). It is kept as the fallback when the fold leaves
a peak behind (e.g. dots whose size follows the picture's tone), with `radius` in FFT bins.

Stage: (img, report) -> (img, report). Low-confidence detections are only noted.
"""

import numpy as np
from scipy import ndimage

from unfilter.detect.fft_peaks import DC_RADIUS, MIN_LIGHT, lattice_points, low_order_points
from unfilter.inverse import descreen
from unfilter.report import CONFIDENT, Detection, FilterReport
from unfilter.spectrum import notch_filter, periodic_part, wrap

RADIUS = 2.0  # FFT bins, Gaussian notch fallback
BINS_1D = 64  # phase bins across one cell of a line pattern
BINS_2D = 32  # per axis for a screen (32 x 32 cell positions)
MIN_DIVISOR = 0.05  # never divide by less (a pattern this dark has left nothing to divide)
MIN_GAIN = 0.15  # where g < this, 8-bit detail is gone: lost (same rule as synth.base)
FOLD_FAILED = 0.5  # the fold left over half of the pattern's power: it does not fit
#   (multiplied screens on 60 real crops left <= 0.22; AM screens 0.58 and 1.0)
TABLE_SAMPLES = 150_000  # pixels used for the pattern table (~150 per cell position)
UNDO_ORDER = ("scanlines", "halftone")  # presets add halftone, then scanlines: undo reversed


def _phase(shape: tuple[int, int], f: np.ndarray) -> np.ndarray:
    """Position of each pixel inside its lattice cell along f, 0..1."""
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width]
    return (f[0] * xx + f[1] * yy) % 1.0


def _medians(ratio, labels, lit, count) -> tuple[np.ndarray, np.ndarray]:
    """Median ratio per label (0..count-1) over lit pixels; and which labels had any pixel."""
    groups = np.where(lit, labels + 1, 0)  # 0 = ignored by ndimage
    counts = np.bincount(groups.ravel(), minlength=count + 1)[1:]
    # A bin with a handful of stray pixels (phase drift at the picture's edge) gives a noisy
    # median that bent the curve between its neighbours: keep bins with >= 10% of typical.
    typical = np.median(counts[counts > 0]) if counts.any() else 0
    filled = counts >= max(3, 0.1 * typical)
    table = np.asarray(ndimage.median(ratio, groups, np.arange(1, count + 1)), dtype=np.float64)
    return table, filled  # table is garbage where not filled (scipy returns junk there)


def _untouched(values: np.ndarray) -> float:
    """Table value where the pattern leaves the picture alone (g = 1): the brightest cell
    positions. Median of the top 20%, not the max: with few lit pixels per position the max
    of 1024 noisy medians sat too high, and dividing by it brightened the picture."""
    top = np.sort(values)[-max(1, len(values) // 5) :]
    return float(np.median(top))


def _gain_1d(u, ratio, lit) -> np.ndarray:
    labels = np.minimum((u * BINS_1D).astype(int), BINS_1D - 1)
    table, filled = _medians(ratio, labels, lit, BINS_1D)
    if not filled.any():
        return np.ones_like(u)
    groups = np.where(lit, labels + 1, 0).ravel()
    sums = np.bincount(groups, weights=u.ravel(), minlength=BINS_1D + 1)[1:]
    counts = np.bincount(groups, minlength=BINS_1D + 1)[1:]
    centres = sums / np.maximum(counts, 1)  # mean phase of the pixels in each bin
    # Interpolate between the phases that actually occur: an integer period (3 px scanlines)
    # only ever hits 3 of the 64 bins.
    gain = np.interp(u, centres[filled], table[filled], period=1.0)
    return gain / _untouched(table[filled])


def _gain_2d(u, v, ratio, lit) -> np.ndarray:
    n = BINS_2D
    iu, iv = np.minimum((u * n).astype(int), n - 1), np.minimum((v * n).astype(int), n - 1)
    table, filled = _medians(ratio, iu * n + iv, lit, n * n)
    if not filled.any():
        return np.ones_like(u)
    table, filled = table.reshape(n, n), filled.reshape(n, n)
    # Bilinear between bin centres (smooth dot edges), using only bins that have data.
    cu, cv = u * n - 0.5, v * n - 0.5
    u0, v0 = np.floor(cu).astype(int), np.floor(cv).astype(int)
    tu, tv = cu - u0, cv - v0
    total, weight = np.zeros_like(u), np.zeros_like(u)
    for du, wu in ((0, 1 - tu), (1, tu)):
        for dv, wv in ((0, 1 - tv), (1, tv)):
            a, b = (u0 + du) % n, (v0 + dv) % n
            w = wu * wv * filled[a, b]
            total += w * np.where(filled[a, b], table[a, b], 0.0)
            weight += w
    fallback = np.median(table[filled])
    gain = np.where(weight > 1e-9, total / np.maximum(weight, 1e-9), fallback)
    return gain / _untouched(table[filled])


def pattern_gain(channel: np.ndarray, f1, f2, period: float) -> np.ndarray:
    """g at every pixel (1 = untouched) for a pattern on the lattice f1 (, f2).

    blurred = the picture with the pattern averaged away, times the pattern's mean, so
    pixel / blurred = g / mean(g). The brightest phase is taken as g = 1: a multiplied
    overlay only darkens, and between its dots / lines it leaves the picture as it was."""
    x = channel.astype(np.float64)
    blurred = ndimage.gaussian_filter(x, 0.6 * period)  # ~0.1% of the pattern survives
    lit = blurred > MIN_LIGHT
    if lit.sum() > TABLE_SAMPLES:  # a fixed random subset is plenty for medians (and 4x faster)
        lit &= np.random.default_rng(0).random(lit.shape) < TABLE_SAMPLES / lit.sum()
    ratio = x / np.maximum(blurred, 1e-6)
    u = _phase(x.shape, np.asarray(f1))
    if f2 is None:
        return _gain_1d(u, ratio, lit)
    return _gain_2d(u, _phase(x.shape, np.asarray(f2)), ratio, lit)


def fold_divide(img: np.ndarray, detection: Detection) -> tuple[np.ndarray, np.ndarray]:
    """(picture with the pattern divided out, gain actually applied: min over channels)."""
    params = detection.params
    period = float(params.get("cell", params["period"]))  # the larger spacing of a screen
    weight = 1.0
    if detection.mask is not None:  # pattern only in part of the picture: feather its edge
        weight = np.clip(
            ndimage.gaussian_filter(detection.mask.astype(np.float64), 2 * period), 0, 1
        )
    out = np.empty_like(img, dtype=np.float32)
    applied = np.ones(img.shape[:2])
    for c in range(3):
        g = pattern_gain(img[..., c], params["f1"], params["f2"], period)
        g = 1.0 - weight * (1.0 - g)  # colour dots darken each channel differently
        out[..., c] = img[..., c] / np.maximum(g, MIN_DIVISOR)
        applied = np.minimum(applied, g)
    return np.clip(out, 0.0, 1.0), applied


def gaussian_notch(img: np.ndarray, freqs, radius: float = RADIUS) -> np.ndarray:
    """Per channel: cut a smooth Gaussian hole of `radius` bins at each frequency (and its
    mirror) from the seamless part of the picture, then add the smooth part back."""
    response = notch_filter(img.shape[:2], freqs, radius)
    out = np.empty(img.shape, dtype=np.float32)
    for c in range(img.shape[2]):
        periodic, smooth = periodic_part(img[..., c])
        out[..., c] = np.real(np.fft.ifft2(np.fft.fft2(periodic) * response)) + smooth
    return out


def lattice_power(img: np.ndarray, params: dict) -> float:
    """Power of the picture at the pattern's strongest lattice points (all channels), from
    the seamless part. Linear, not log: a 0.3% leftover pattern still makes a peak that
    stands out in log units (the fold left "54 of 60 peaks" while PSNR was 49 dB)."""
    height, width = img.shape[:2]
    power = _spectrum_power(img)
    total = 0.0
    for fx, fy in pattern_frequencies(params, order=3):
        rows = [(round(fy * height) + d) % height for d in (-1, 0, 1)]
        cols = [(round(fx * width) + d) % width for d in (-1, 0, 1)]
        total += power[np.ix_(rows, cols)].max(axis=(0, 1)).sum()  # strongest bin, per channel
    return float(total)


def pattern_frequencies(params: dict, order: int | None = None) -> list[tuple[float, float]]:
    """The pattern's lattice points folded back by aliasing, those near 0 left out: for 3 px
    lines 3 * 1/3 = 1 is the picture's own mean (a notch there wiped the picture)."""
    if order is None:
        points = lattice_points(params["f1"], params["f2"])
    else:
        points = low_order_points(params["f1"], params["f2"], order=order)
    points = wrap(points)
    keep = np.hypot(points[:, 0], points[:, 1]) >= DC_RADIUS
    return [tuple(map(float, f)) for f in points[keep]]


def _spectrum_power(img: np.ndarray) -> np.ndarray:
    """|FFT|^2 of the seamless part, (H, W, C)."""
    return np.stack(
        [np.abs(np.fft.fft2(periodic_part(img[..., c])[0])) ** 2 for c in range(img.shape[2])],
        axis=-1,
    )


def apply(
    img: np.ndarray, report: FilterReport, radius: float = RADIUS, broad_screens: bool = False
) -> tuple[np.ndarray, FilterReport]:
    """Undo the confident scanlines / halftone detections in the report.

    A broad screen (smeared peaks) is only descreened with broad_screens=True: a mesh or
    screen-tone in the art itself looks the same, and descreening blurs (1 of 50 clean
    Edgerunners crops had one). Without it the report says what was found."""
    out = img
    lost = np.zeros(img.shape[:2], dtype=bool)
    ran = []  # stages in the order they ran: "notch" (fold) and / or "descreen"
    for kind in UNDO_ORDER:
        for detection in [d for d in report.detections if d.type == kind]:
            period = detection.params["period"]
            if not detection.confident:
                report = report.with_note(
                    f"{kind}: possible pattern (period {period:.2f} px) but confidence "
                    f"{detection.confidence:.2f} < {CONFIDENT}; not removed"
                )
                continue
            if detection.params.get("broad") and not broad_screens:
                cell = detection.params["cell"]
                share = 1.0 if detection.mask is None else float(detection.mask.mean())
                report = report.with_note(
                    f"{kind}: possible colour / AM screen ({cell:.1f} px cells, {share:.0%} of "
                    "the picture) not removed: it could be texture in the art itself; "
                    "allow broad screens (--am-descreen) to descreen it"
                )
                continue
            if detection.params.get("am"):
                # dots that follow the picture: no fixed pattern to divide out (see descreen)
                out, gone = descreen.apply(out, detection)
                lost |= gone
                cell = detection.params["cell"]
                report = report.with_note(
                    f"{kind}: colour / AM screen ({cell:.1f} px cells, dots follow the tone): "
                    f"low-passed inside its mask; detail finer than ~{cell:.0f} px is gone"
                )
                ran.append("descreen")
                continue
            folded, gain = fold_divide(out, detection)
            before = lattice_power(out, detection.params)
            left = lattice_power(folded, detection.params) / max(before, 1e-12)
            if left <= FOLD_FAILED:
                out = folded
                lost |= gain < MIN_GAIN
                ran.append("notch")
            elif kind == "halftone":
                # not one fixed pattern: the dots follow the picture (an AM screen)
                out, gone = descreen.apply(out, detection)
                lost |= gone
                report = report.with_note(
                    f"halftone: the fold left {left:.0%} of the screen, so its dots follow "
                    f"the picture (AM): low-passed instead; detail finer than "
                    f"~{detection.params['cell']:.0f} px is gone"
                )
                ran.append("descreen")
            else:
                points = pattern_frequencies(detection.params)
                out = np.clip(gaussian_notch(folded, points, radius), 0, 1)
                lost |= gain < MIN_GAIN
                report = report.with_note(
                    f"{kind}: the fold left {left:.0%} of the pattern; Gaussian notch "
                    f"r={radius} applied at its frequencies"
                )
                ran.append("notch")
    if not ran:
        return img, report
    report = report.with_lost(lost)
    for stage in dict.fromkeys(ran):  # each once, in order
        report = report.with_stage(stage)
    return out.astype(np.float32), report
