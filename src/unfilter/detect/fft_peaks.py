"""Periodic overlays as a lattice of spectrum peaks: scanlines (1D) vs halftone screens (2D).

A pattern that repeats every `period` px puts sharp peaks in the 2D spectrum at its frequency
and at whole multiples of it (harmonics). Scanlines repeat in one direction, so their peaks lie
on one line through the centre (the vertical axis for horizontal lines). A halftone screen
repeats in two directions: a grid ("lattice") of peaks, square when the screen was, oblique
when the picture was resized afterwards. Picture content spreads its energy smoothly, so we
keep points far above their neighbourhood, then look for the lattice that explains most.

1. log spectrum of each colour channel (seamless part, see spectrum.periodic_part), DC
   suppressed; a coloured screen can be nearly invisible in brightness alone;
2. peaks = local maxima >= THRESHOLD above the local median; f and its mirror -f are one pair;
3. candidate base frequencies: the strongest peaks AND differences between them (two lattice
   points differ by a lattice vector, so this finds a fundamental even when its own peak is
   weak), each tried as a 1D line and as a square 2D lattice, pairs of them as an oblique
   one; the one explaining the most peak strength wins (aliasing: compared modulo 1);
4. least squares over its peaks (each refined to sub-bin precision) gives the exact lattice;
5. classify, and measure where in the picture the pattern is present;
6. a second, "broad" pass over a smoothed spectrum finds screens whose peaks are smeared
   over several bins (screen on part of the picture, resized, JPEG'd: sample 3).
"""

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import ndimage

from unfilter.report import Detection
from unfilter.spectrum import log_spectrum, refine_peak, windowed, wrap

THRESHOLD = 2.0  # log units: a peak is >= e^2 ~ 7x the local median of |FFT|
BACKGROUND = 9  # px, window of that local median
DC_RADIUS = 0.04  # cycles/px; slower patterns (period > 25 px) are not screens
TOLERANCE = 1.2  # bins between a peak and a trial lattice point (+0.1 per harmonic order)
FIT_TOLERANCE = 1.0  # bins, once the lattice is exact (a peak's own bin is off <= 0.71)
KNOWN_TOLERANCE = 1.5  # bins: a peak this close to a found overlay's point is that overlay's
CANDIDATES = 8  # strongest peaks refined; they and their differences are tried as a base
HARMONICS = 6  # multiples checked along each lattice axis (aliased ones included)
REFINE_PEAKS = 12  # strongest explained peaks used for the least-squares fit
MAX_LATTICES = 3  # e.g. halftone + scanlines + JPEG grid in one picture
PROMINENCE_ZERO, PROMINENCE_FULL = 2.0, 3.5  # strongest peak -> confidence 0..1
PRESENT_SNR = 2.0  # pattern present where its local amplitude beats off-lattice control x2
SCREEN_PEAKS = 8  # a screen explaining fewer peaks is weaker evidence (any 2 make a square)
MIN_SCREEN_PEAKS = 5  # below this a square lattice is not even considered
FULL_COVERAGE = 0.25  # present in >= 25% of the lit picture -> no coverage penalty
GLOBAL_COVERAGE = 0.6  # lines present in >= 60%: on the whole picture (mask None)
SCREEN_GLOBAL = 0.9  # an AM screen is low-passed (blurred) away: >= 90% before global
MIN_LIGHT = 0.05  # darker than this, a multiplied pattern is invisible
JPEG_PERIODS = (8.0, 16.0)  # JPEG block grid: axis-aligned, 8 px (16 with chroma subsampling)
JPEG_MATCH = 0.002  # exact: a block grid is 8.000 px, a 7.96 px screen at 0.4 deg is not
OBLIQUE_BASES = 12  # candidates paired up as the two axes of an oblique lattice
MIN_AXIS_ANGLE = 20.0  # degrees between the axes of an oblique lattice, at least
PRESENT_FLOOR = 0.25  # and at least this part of the pattern's typical (90th pct) strength
BLOB_SMOOTH = 2.0  # bins: Gaussian on the log spectrum before looking for broad peaks
BLOB_STEP, BLOB_SIZE = 4, 11  # background: median of 11 x 11 on a 4x reduced spectrum
BLOB_THRESHOLD = 1.0  # log units above that background
BLOB_RAY = 0.7  # ... and above the line through the centre it sits on (picture edges)
BLOB_TOLERANCE = 2.0  # bins between a broad peak and its lattice point
BLOB_CANDIDATES = 10
MIN_BLOBS = 6  # a broad screen must explain this many broad peaks (clean frames: median 2)
BLOB_FULL = 1.0  # blob height above BLOB_THRESHOLD for full confidence
AM_SLOPE = -0.25  # log strength vs log tone slope below this: the dots follow the tone
#   (measured: 20 am_halftone fixtures -0.28..-1.36, 19 of them <= -0.55; 63 multiplied
#   screens on real crops -0.17..+0.25. Biased towards AM: folding an AM screen ruins it
#   (PSNR 10-18 dB), descreening a multiplied one only softens it)
ROT90 = np.array([[0.0, -1.0], [1.0, 0.0]])  # turns (fx, fy) by 90 degrees


@dataclass(frozen=True, eq=False)
class Peak:
    f: np.ndarray  # (fx, fy) cycles/px at the FFT bin, upper half-plane
    prominence: float  # log units above the local median (strongest channel)


@dataclass(frozen=True, eq=False)
class Lattice:
    f1: np.ndarray  # first axis, cycles/px (sub-bin)
    f2: np.ndarray | None  # second axis; None = lines (only multiples of f1)
    peaks: tuple  # ((Peak, i, j), ...): peak ~ i * f1 + j * f2 (mod 1)
    share: float  # part of all peak evidence (see _evidence) these explain
    broad: bool = False  # found from broad peaks (a local or irregular screen)

    @property
    def two_d(self) -> bool:
        return self.f2 is not None

    @property
    def square(self) -> bool:
        return self.two_d and bool(np.allclose(self.f2, ROT90 @ self.f1, atol=1e-9))

    @property
    def period(self) -> float:
        return 1.0 / float(np.hypot(*self.f1))

    @property
    def period2(self) -> float | None:
        return None if self.f2 is None else 1.0 / float(np.hypot(*self.f2))

    @property
    def cell(self) -> float:
        """The larger spacing between pattern rows: the scale to blur the pattern away."""
        return max(self.period, self.period2 or 0.0)

    @property
    def angle(self) -> float:
        """Direction of f1 in degrees; a square screen repeats every 90, otherwise 180."""
        turn = 90.0 if self.square else 180.0
        return math.degrees(math.atan2(self.f1[1], self.f1[0])) % turn

    @property
    def prominence(self) -> float:
        return max(p.prominence for p, _, _ in self.peaks)


def _evidence(peaks, broad: bool = False) -> float:
    """How much a set of peaks says: their height above the threshold (+0.1 so each counts).
    One clear peak outweighs several that barely pass (sidebands of another pattern)."""
    floor = BLOB_THRESHOLD if broad else THRESHOLD
    return sum(p.prominence - floor + 0.1 for p in peaks)


def _canonical(f: np.ndarray) -> np.ndarray:
    """One representative of the mirror pair {f, -f}: both folded into (-0.5, 0.5], the one
    with the larger fy (then larger fx) kept."""
    a, b = -wrap(-f), -wrap(f)
    return a if (a[1], a[0]) >= (b[1], b[0]) else b


def _channels(img: np.ndarray) -> list[np.ndarray]:
    return [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]


def _along_axis(line: np.ndarray) -> np.ndarray:
    """Median of each point's neighbours 5..12 bins away along a 1D spectrum line (wraps).
    The gap keeps a peak's own leakage (bins 1..4 next to it) out of its background."""
    offsets = [o for o in range(-12, 13) if abs(o) >= 5]
    return np.median(np.stack([np.roll(line, o) for o in offsets]), axis=0)


def _background(magnitude: np.ndarray) -> np.ndarray:
    """Local level a peak must stand out of.

    A 9 x 9 median (done as 1 x 9 then 9 x 1, ~5x faster) leaves one bright point out of its
    own background. But horizontal and vertical edges in the picture draw bright LINES along
    the spectrum's axes - and the vertical axis is where scanlines live. A 1 px line drops out
    of a 2D median too, so on the axes every point of it looked like a peak. There the level
    is also taken along the axis itself: a scanline peak must stand out of the line."""
    background = ndimage.median_filter(magnitude, size=(1, BACKGROUND), mode="wrap")
    background = ndimage.median_filter(background, size=(BACKGROUND, 1), mode="wrap")
    height, width = magnitude.shape
    cy, cx = height // 2, width // 2
    for col in (cx - 1, cx, cx + 1):  # the vertical axis (fx = 0) and its neighbours
        background[:, col] = np.maximum(background[:, col], _along_axis(magnitude[:, col]))
    for row in (cy - 1, cy, cy + 1):  # the horizontal axis (fy = 0)
        background[row, :] = np.maximum(background[row, :], _along_axis(magnitude[row, :]))
    return background


def find_peaks(img: np.ndarray) -> list[Peak]:
    """Spectrum peaks well above their surroundings (in any channel), one per mirror pair,
    strongest first. `img` is (H, W, C) or a single (H, W) channel."""
    prominence = None
    for channel in _channels(img):
        magnitude = log_spectrum(channel)
        p = magnitude - _background(magnitude)
        prominence = p if prominence is None else np.maximum(prominence, p)
    height, width = prominence.shape
    fy = (np.arange(height) - height // 2)[:, None] / height
    fx = (np.arange(width) - width // 2)[None, :] / width
    prominence[np.hypot(fx, fy) < DC_RADIUS] = 0.0  # the picture's own slow shading
    # the spectrum wraps around (+0.5 and -0.5 are the same frequency): filter with mode=wrap
    local_max = ndimage.maximum_filter(prominence, size=5, mode="wrap")
    is_peak = (prominence == local_max) & (prominence > THRESHOLD)
    rows, cols = np.nonzero(is_peak)
    peaks, seen = [], set()
    for row, col in sorted(zip(rows, cols, strict=True), key=lambda rc: -prominence[rc]):
        f = _canonical(np.array([fx[0, col], fy[row, 0]]))
        key = (round(f[0] * width), round(f[1] * height))
        if key not in seen:  # its mirror was already kept
            seen.add(key)
            peaks.append(Peak(f, float(prominence[row, col])))
    return peaks


def find_blobs(img: np.ndarray) -> list[Peak]:
    """Broad spectrum peaks, strongest first, one per mirror pair.

    A screen on only part of the picture, or slightly irregular (resized, JPEG'd), smears
    each peak over several bins and a 9-bin median swallows it. Here: the log spectrum
    smoothed, minus a wide median (11 x 11 on a 4x reduced copy, ~44 bins: cheap). The axes
    are left out (picture edges; scanlines there are sharp and found by find_peaks), and a
    blob must also stand out of the line through the centre it sits on: a straight edge in
    the picture draws such a line at its own angle, and blobs along it made fake screens."""
    prominence, smoothed = None, []
    for channel in _channels(img):
        magnitude = ndimage.gaussian_filter(log_spectrum(channel), BLOB_SMOOTH, mode="wrap")
        small = ndimage.median_filter(_reduce(magnitude, BLOB_STEP), size=BLOB_SIZE, mode="wrap")
        background = np.repeat(np.repeat(small, BLOB_STEP, axis=0), BLOB_STEP, axis=1)
        p = magnitude - background[: magnitude.shape[0], : magnitude.shape[1]]
        prominence = p if prominence is None else np.maximum(prominence, p)
        smoothed.append(magnitude)
    height, width = prominence.shape
    cy, cx = height // 2, width // 2
    fy = (np.arange(height) - cy)[:, None] / height
    fx = (np.arange(width) - cx)[None, :] / width
    prominence[np.hypot(fx, fy) < DC_RADIUS] = 0.0
    prominence[cy - 2 : cy + 3, :] = 0.0
    prominence[:, cx - 2 : cx + 3] = 0.0
    local_max = ndimage.maximum_filter(prominence, size=15, mode="wrap")
    rows, cols = np.nonzero((prominence == local_max) & (prominence > BLOB_THRESHOLD))
    blobs, seen = [], set()
    for row, col in sorted(zip(rows, cols, strict=True), key=lambda rc: -prominence[rc]):
        if not any(_above_ray(m, row, col) > BLOB_RAY for m in smoothed):
            continue  # part of a line through the centre: a picture edge, not a screen
        f = _canonical(np.array([fx[0, col], fy[row, 0]]))
        key = (round(f[0] * width), round(f[1] * height))
        if key not in seen:
            seen.add(key)
            blobs.append(Peak(f, float(prominence[row, col])))
    return blobs


def _above_ray(magnitude: np.ndarray, row: int, col: int) -> float:
    """Height of (row, col) over the median of its own ray from the centre, 5..15 bins in
    and out (the gap keeps the blob's own spread out of it)."""
    height, width = magnitude.shape
    dy, dx = row - height // 2, col - width // 2
    radius = math.hypot(dx, dy)
    steps = np.array([o for o in range(-15, 16) if abs(o) >= 5], dtype=np.float64)
    scale = (radius + steps) / radius
    ys, xs = height // 2 + dy * scale, width // 2 + dx * scale
    keep = (scale > 0.2) & (ys >= 0) & (ys <= height - 1) & (xs >= 0) & (xs <= width - 1)
    if keep.sum() < 6:
        return np.inf  # too short a ray to judge
    line = ndimage.map_coordinates(magnitude, [ys[keep], xs[keep]], order=1)
    return float(magnitude[row, col] - np.median(line))


def _on_axis(f: np.ndarray, shape: tuple[int, int]) -> bool:
    """Within 1.5 bins of the spectrum's horizontal or vertical axis (folded by aliasing)."""
    fx, fy = wrap(f)
    return abs(fx * shape[1]) <= 1.5 or abs(fy * shape[0]) <= 1.5


def _bins(d: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Length of frequency differences (..., 2) measured in FFT bins."""
    return np.hypot(d[..., 0] * shape[1], d[..., 1] * shape[0])


def harmonics(two_d: bool) -> np.ndarray:
    """(i, j) multiples of the lattice axes, (0, 0) left out."""
    steps = range(-HARMONICS, HARMONICS + 1)
    return np.array([(i, j) for i in steps for j in (steps if two_d else (0,)) if i or j])


def _basis(f1, f2) -> np.ndarray:
    f2 = np.zeros(2) if f2 is None else np.asarray(f2, dtype=np.float64)
    return np.stack([np.asarray(f1, dtype=np.float64), f2])


def lattice_points(f1, f2=None) -> np.ndarray:
    """All i * f1 + j * f2 up to HARMONICS (cycles/px, not yet folded back by aliasing)."""
    return harmonics(f2 is not None) @ _basis(f1, f2)


def _explain(f1, f2, peaks: list[Peak], shape, exact: bool = False, broad: bool = False):
    """(peak, i, j) for every peak that sits on the lattice i * f1 + j * f2 (f2 None: lines)."""
    combos = harmonics(f2 is not None)
    predicted = combos @ _basis(f1, f2)
    order = np.abs(combos).sum(axis=1)
    if broad:  # smeared peaks: their centres are only known to ~1-2 bins
        tolerance = BLOB_TOLERANCE + (0.0 if exact else 0.15) * order
    elif exact:  # fitted lattice: a loose tolerance would swallow other patterns' peaks
        tolerance = np.full(len(combos), FIT_TOLERANCE)
    else:  # trial base from one peak: its error grows with the multiple
        tolerance = TOLERANCE + 0.1 * order
    where = np.array([p.f for p in peaks])
    distance = _bins(wrap(where[:, None, :] - predicted[None, :, :]), shape)  # mod 1: aliasing
    # Among the multiples within tolerance take the LOWEST one (distance only breaks ties).
    # With aliasing several can land on one point: for a 3 px pattern 3 * f is a whole cycle,
    # so (1, 6) sits exactly where (1, 0) does and must not count as a second direction.
    cost = np.where(distance <= tolerance, order + 1e-3 * distance, np.inf)
    best = np.argmin(cost, axis=1)
    return [
        (peak, int(combos[b, 0]), int(combos[b, 1]))
        for peak, b, row in zip(peaks, best, cost, strict=True)
        if np.isfinite(row[b])
    ]


def _refined(peak: Peak, signal: np.ndarray, cache: dict) -> np.ndarray:
    """Sub-bin position of a peak, computed once per peak."""
    if id(peak) not in cache:
        cache[id(peak)] = np.array(refine_peak(signal, peak.f))
    return cache[id(peak)]


def low_order_points(f1, f2=None, order: int = 2) -> np.ndarray:
    """Lattice points i * f1 + j * f2 with 0 < |i| + |j| <= order (the strongest ones)."""
    combos = harmonics(f2 is not None)
    return combos[np.abs(combos).sum(axis=1) <= order] @ _basis(f1, f2)


def _joint(f1, f2, peaks: list[Peak], shape, offsets: np.ndarray) -> list[Peak]:
    """Peaks at (a strong point of an overlay already found) + (a point of this lattice).

    Two overlays multiply, so the spectrum has peaks at sums of their frequencies. Credit
    them to the new lattice too (at half weight: the line s - h1 also "explains" s's sums):
    scanlines alone have 2 peaks, but with a screen on top dozens of sum peaks are theirs."""
    if not len(offsets) or not peaks:
        return []
    own = low_order_points(f1, f2, order=3)
    sums = (offsets[:, None, :] + own[None, :, :]).reshape(-1, 2)
    where = np.array([p.f for p in peaks])
    distance = _bins(wrap(where[:, None, :] - sums[None, :, :]), shape)
    hit = distance.min(axis=1) <= TOLERANCE + 0.3  # trial base: allow its error at order 3
    return [p for p, h in zip(peaks, hit, strict=True) if h]


def _least_squares(f1, f2, kind: str, explained: list, signal: np.ndarray, cache: dict):
    """Exact axes from many peaks: peak = i f1 + j f2 + whole aliasing cycles. High harmonics
    carry i times the leverage, so the fit is far finer than one peak. A square lattice has
    one unknown axis (f2 = rot90 f1), an oblique one two."""
    rows, targets = [], []
    strongest = sorted(explained, key=lambda e: -e[0].prominence)[:REFINE_PEAKS]
    for peak, i, j in strongest:
        q = _refined(peak, signal, cache)
        guess = i * np.asarray(f1) + (0.0 if f2 is None else j * np.asarray(f2))
        targets.append(q - np.round(q - guess))  # whole cycles lost to aliasing put back
        if kind == "oblique":
            rows.append(np.hstack([i * np.eye(2), j * np.eye(2)]))
        else:
            rows.append(i * np.eye(2) + (j * ROT90 if kind == "square" else 0.0))
    solution = np.linalg.lstsq(np.vstack(rows), np.concatenate(targets), rcond=None)[0]
    if kind == "oblique":
        return _reduced(solution[:2], solution[2:])
    return solution, (ROT90 @ solution if kind == "square" else None)


def _reduced(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The shortest basis of the same lattice (Lagrange-Gauss): |a| <= |b|, |a.b| <= |a|^2/2.
    Many pairs of axes describe one oblique lattice; this one is unique and the most even."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    for _ in range(32):
        if a @ a > b @ b:
            a, b = b, a
        step = round(float(a @ b) / float(a @ a))
        if step == 0:
            break
        b = b - step * a
    return a, b


def _candidates(peaks: list[Peak], signal: np.ndarray, cache: dict, count: int) -> list:
    """Strongest peaks (sub-bin), their sums and differences, and the "parents" of all of
    those, as possible base frequencies.

    Big dots make the (2, 1) harmonics stronger than the fundamental; sums and differences of
    such odd points only reach the 45-degree sub-lattice. Its parent (f + rot90 f) / 2 is the
    true screen, as f / 2 is for a harmonic. Parents that do not exist fail the base check."""
    shape = signal.shape[1:]
    refined = [_refined(p, signal, cache) for p in peaks[:count]]
    options = list(refined)
    for a in range(len(refined)):
        for b in range(a + 1, len(refined)):
            for d in (refined[a] - refined[b], refined[a] + refined[b]):  # mirrors: +- both
                options.append(_canonical(d))
    options += [g for f in list(options) for g in (f / 2, (f + ROT90 @ f) / 2)]
    unique = []
    for f in options:
        slow = np.hypot(*wrap(f)) < DC_RADIUS
        if not slow and all(_bins(wrap(f - u), shape) > 0.5 for u in unique):
            unique.append(f)
    return unique


def _drop_mixes(ranked: list, known: np.ndarray, shape) -> list:
    """Later rounds: drop screens whose peaks are almost all (old overlay point) + k * s for
    the best new line pattern s. Two overlays multiply, so their sum peaks form lattices of
    their own (screen h + scanlines s gave an oblique "screen" -h1 + h2 + s, h1 + h2 + 2 s)
    that explain more peaks directly than s does; the overlay is s."""
    lines = [r for r in ranked if r[3] == "lines"][:5]  # the best few line patterns
    if not lines:
        return ranked
    base = np.vstack([np.zeros((1, 2)), known])
    families = []
    for line in lines:
        multiples = np.array([k * np.asarray(line[1]) for k in range(-3, 4)])
        families.append((base[:, None, :] + multiples[None, :, :]).reshape(-1, 2))
    kept = []
    for entry in ranked:
        if entry[3] != "lines":
            where = np.array([p.f for p, _, _ in entry[4]])
            if any(
                np.mean(
                    _bins(wrap(where[:, None, :] - sums[None]), shape).min(axis=1)
                    <= KNOWN_TOLERANCE
                )
                >= 0.8
                for sums in families
            ):
                continue
        kept.append(entry)
    return kept


def _hypotheses(candidates: list, lines: bool, oblique: bool = True) -> list:
    """(f1, f2, kind) to try: each candidate as lines and as a square screen, and pairs of the
    strongest ones as the two axes of an oblique screen."""
    tried = []
    for f in candidates:
        if lines:
            tried.append((f, None, "lines"))
        tried.append((f, ROT90 @ f, "square"))
    for a, b in combinations(candidates[:OBLIQUE_BASES] if oblique else [], 2):
        size = np.hypot(*a) * np.hypot(*b)
        sine, cosine = abs(a[0] * b[1] - a[1] * b[0]) / size, abs(a @ b) / size
        nearly_square = cosine < 0.03 and abs(np.hypot(*a) / np.hypot(*b) - 1) < 0.03
        if sine >= math.sin(math.radians(MIN_AXIS_ANGLE)) and not nearly_square:
            tried.append((a, b, "oblique"))
    return tried


KIND_RANK = {"square": 2, "oblique": 1, "lines": 0}  # on a tie: the screen, square first


def fit_lattices(
    peaks: list[Peak],
    signal: np.ndarray,
    cache: dict,
    keep: int = 3,
    offsets=None,
    broad: bool = False,
    known=None,
) -> list:
    """The `keep` best different lattices through `peaks`, best first, each refined
    (`signal` = spectrum.windowed(img), `cache` = sub-bin peak positions; `offsets` = low-order
    points of overlays already found, see _joint; `broad`: the peaks are smeared blobs;
    `known`: all points (and sums) of the overlays already found)."""
    offsets = np.zeros((0, 2)) if offsets is None else offsets
    known = np.zeros((0, 2)) if known is None else known
    shape = signal.shape[1:]
    total = _evidence(peaks, broad)

    def share_of(explained, f1, f2) -> float:
        direct = {id(p) for p, _, _ in explained}
        joint = [p for p in _joint(f1, f2, peaks, shape, offsets) if id(p) not in direct]
        found = _evidence((p for p, _, _ in explained), broad)
        return (found + 0.5 * _evidence(joint, broad)) / total

    ranked = []
    candidates = _candidates(peaks, signal, cache, BLOB_CANDIDATES if broad else CANDIDATES)
    # Sharp pass: oblique screens only while nothing was found - sums of a screen and lines
    # always look like an oblique lattice, and a second oblique screen on top of another is
    # not a thing these edits do. The broad pass looks for one screen only (sample 3's is
    # oblique, found after its scanlines).
    oblique = broad or not len(known)
    for f1, f2, kind in _hypotheses(candidates, lines=not broad, oblique=oblique):
        explained = _explain(f1, f2, peaks, shape, broad=broad)
        if not explained:
            continue
        # The axes themselves must show: a pattern with nothing at f does not repeat every
        # 1/f, it repeats at a multiple's period. For a 0 / 90 degree square screen its axes
        # lie on the spectrum's axes, where picture edges hide weak peaks: excused there only
        # (lines and oblique screens excused this way made "common divisor" lattices, e.g.
        # 1/16 px from 4 px scanlines and a 5.45 px screen row).
        first = {(i, j) for _, i, j in explained if abs(i) + abs(j) == 1}
        excuse = kind == "square"
        seen_f1 = {(1, 0), (-1, 0)} & first or (excuse and _on_axis(f1, shape))
        seen_f2 = f2 is None or {(0, 1), (0, -1)} & first or (excuse and _on_axis(f2, shape))
        if not seen_f1 or not seen_f2:
            continue
        # A new overlay shares no strong point with those found before: a lattice that does
        # is a MIX (screen point h1 + 2 h2 and scanlines - h2 made an oblique "screen").
        if len(known):
            mine = low_order_points(f1, f2)
            gaps = _bins(wrap(mine[:, None, :] - known[None, :, :]), shape)
            if gaps.min() <= (BLOB_TOLERANCE if broad else FIT_TOLERANCE):
                continue
        if f2 is not None:
            if len(explained) < (MIN_BLOBS if broad else MIN_SCREEN_PEAKS):
                continue
            # a screen is about as strong across f1 as along it
            along = max((p.prominence for p, _, j in explained if j == 0), default=0.0)
            across = max((p.prominence for p, _, j in explained if j != 0), default=0.0)
            if min(along, across) < 0.5 * max(along, across):
                continue
        order = np.mean([abs(i) + abs(j) for _, i, j in explained])
        # Most explained strength first (2% steps); then the one reaching its peaks with the
        # LOWEST multiples; then the screen; then the lowest frequency. A harmonic of the
        # true lattice loses on strength (it misses the odd peaks); a lattice near 0.5 that
        # aliasing folds onto everything loses on order; mod 1 the multiples of 2/5 are the
        # multiples of 1/5, and the fundamental 1/5 is kept.
        score = (
            round(share_of(explained, f1, f2) / 0.02),
            -round(float(order), 2),
            KIND_RANK[kind],
            -float(np.hypot(*f1)),
        )
        ranked.append((score, f1, f2, kind, explained))
    ranked.sort(key=lambda r: r[0], reverse=True)
    if len(known):
        ranked = _drop_mixes(ranked, known, shape)
    lattices, seen = [], []
    for _, f1, f2, kind, explained in ranked:
        members = (kind == "lines", frozenset(id(p) for p, _, _ in explained))
        if members in seen:  # the same lattice reached from another base (e.g. -f1)
            continue
        seen.append(members)
        f1, f2 = _least_squares(f1, f2, kind, explained, signal, cache)
        explained = _explain(f1, f2, peaks, shape, exact=True, broad=broad) or explained
        lattices.append(Lattice(f1, f2, tuple(explained), share_of(explained, f1, f2), broad))
        if len(lattices) == keep:
            break
    return lattices


def fit_lattice(peaks: list[Peak], signal: np.ndarray, cache: dict | None = None) -> Lattice | None:
    """Best lattice through `peaks` by spectrum evidence alone."""
    lattices = fit_lattices(peaks, signal, {} if cache is None else cache, keep=1)
    return lattices[0] if lattices else None


def classify(lattice: Lattice) -> str:
    if lattice.two_d and not lattice.square:
        return "halftone"
    angle = lattice.angle % 90.0
    axis_aligned = min(angle, 90.0 - angle) < 0.2
    if axis_aligned and any(abs(lattice.period - p) < JPEG_MATCH * p for p in JPEG_PERIODS):
        return "jpeg_grid"  # left to the JPEG stage, never removed as a screen
    return "halftone" if lattice.two_d else "scanlines"


def _reduce(x: np.ndarray, step: int) -> np.ndarray:
    """Mean over step x step blocks (edges padded): maps that end up smooth anyway."""
    height, width = x.shape
    x = np.pad(x, ((0, -height % step), (0, -width % step)), mode="edge")
    return x.reshape(x.shape[0] // step, step, x.shape[1] // step, step).mean(axis=(1, 3))


def _strength(x, local, wave, step: int, sigma: float) -> np.ndarray:
    """Amplitude of the wave (cos, sin) in channel x, relative to the local brightness."""
    cos, sin = wave
    real = ndimage.gaussian_filter(_reduce(x * cos, step), sigma / step)
    imag = ndimage.gaussian_filter(_reduce(x * sin, step), sigma / step)
    return 2.0 * np.hypot(real, imag) / np.maximum(local, 1e-3)


def _turn(angle: float) -> np.ndarray:
    return np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])


def _controls(lattice: Lattice, avoid: np.ndarray) -> list[np.ndarray]:
    """Two frequencies near the lattice's own (picture detail is similar there) that are as
    far as possible from every peak: a control landing on ANOTHER overlay's peak (1.2 x a
    screen frequency hit 3 px scanlines) made a real screen look absent."""
    options = [s * (_turn(a) @ lattice.f1) for s in (0.8, 1.2) for a in (-0.4, 0.0, 0.4)]
    taken = np.vstack([avoid, -avoid, wrap(lattice_points(lattice.f1, lattice.f2))])

    def clearance(f):
        d = wrap(f - taken)
        return float(np.hypot(d[:, 0], d[:, 1]).min())

    return sorted(options, key=clearance, reverse=True)[:2]


def presence(img: np.ndarray, lattice: Lattice, avoid=None) -> tuple[np.ndarray, float]:
    """(bool map where the pattern is present, share of the lit picture it covers).

    Local strength of a frequency f: multiply by a wave at f, then blur. The pattern's own
    wave turns into a steady value (its amplitude), everything else averages out
    ("demodulation", as in AM radio). Compared with control frequencies just off the lattice:
    picture detail has about as much energy there, a real overlay much more at its own. Any
    channel counts (a yellow screen barely shows in blue, or in brightness). `avoid`: (n, 2)
    frequencies of all spectrum peaks, kept away from the controls."""
    height, width = img.shape[:2]
    avoid = np.zeros((0, 2)) if avoid is None else np.asarray(avoid, dtype=np.float64)
    sigma = max(4.0, 1.5 * lattice.cell)
    step = max(1, int(sigma // 2))  # blur on step x step blocks: same map, far cheaper
    yy, xx = np.mgrid[0:height, 0:width]

    def waves(freqs):
        phases = [2 * np.pi * (f[0] * xx + f[1] * yy) for f in freqs]
        return [(np.cos(p), np.sin(p)) for p in phases]

    axes = [lattice.f1] if lattice.f2 is None else [lattice.f1, lattice.f2]
    own, controls = waves(axes), waves(_controls(lattice, avoid))
    present, coverage = None, 0.0
    for x in _channels(img):
        local = ndimage.gaussian_filter(_reduce(x, step), sigma / step)
        signal = np.mean([_strength(x, local, w, step, sigma) for w in own], axis=0)
        noise = np.mean([_strength(x, local, w, step, sigma) for w in controls], axis=0)
        lit = local > MIN_LIGHT  # a multiplied pattern only shows where its channel is lit
        # Beat the controls AND be a real part of the pattern's usual strength: in flat areas
        # both are ~0 and their ratio alone said "present" (a 30% screen covered 56%).
        typical = np.percentile(signal[lit], 90) if lit.any() else 0.0
        strong = signal > PRESENT_FLOOR * typical
        here = (signal > PRESENT_SNR * np.maximum(noise, 1e-4)) & strong & lit
        present = here if present is None else present | here
        if lit.any():
            coverage = max(coverage, float(here[lit].mean()))
    full = np.repeat(np.repeat(present, step, axis=0), step, axis=1)[:height, :width]
    return full, coverage


def tone_slope(img: np.ndarray, lattice: Lattice, region=None) -> float | None:
    """Slope of log(screen strength relative to local tone) against log(tone), or None.

    A multiplied dot layer darkens every tone by the same share: its relative strength does
    not change with the tone (slope ~0). An AM screen prints the ink each tone needs; in
    mid tones its dot pattern is about equally strong, so relative to the tone it falls as
    1 / tone (slope ~-1), down to no dots in a channel's highlights. A slope, unlike a
    correlation, is not pulled to 0 by noise in the strength. None when no channel has
    enough spread of tones to tell (and then the two look the same)."""
    height, width = img.shape[:2]
    sigma = max(4.0, 1.5 * lattice.cell)
    step = max(1, int(sigma // 2))
    yy, xx = np.mgrid[0:height, 0:width]
    waves = []
    for f in (lattice.f1, lattice.f2):
        phase = 2 * np.pi * (f[0] * xx + f[1] * yy)
        waves.append((np.cos(phase), np.sin(phase)))
    inside = np.ones((height, width)) if region is None else region.astype(np.float64)
    inside = _reduce(inside, step) > 0.5
    best, support = None, 0.0
    for x in _channels(img):
        local = ndimage.gaussian_filter(_reduce(x, step), sigma / step)
        strength = np.mean([_strength(x, local, w, step, sigma) for w in waves], axis=0)
        use = inside & (local > 0.1) & (strength > 1e-3)
        if use.sum() < 30 or np.median(strength[use]) < 0.05:
            continue  # too few pixels, or this channel barely carries the screen
        tone, level = np.log(local[use]), np.log(strength[use])
        if np.std(tone) < 0.1:
            continue  # one flat tone: nothing to compare
        weight = use.sum() * np.std(tone)
        if weight > support:
            best, support = float(np.polyfit(tone, level, 1)[0]), weight
    return best


def _round(f) -> list[float] | None:
    return None if f is None else [round(float(v), 7) for v in f]


def _detection(lattice: Lattice, present: np.ndarray, coverage: float, img) -> Detection:
    if lattice.broad:  # blob heights: 1.0 (threshold) -> 0, 2.0 -> 1
        strength = (lattice.prominence - BLOB_THRESHOLD) / BLOB_FULL
    else:
        strength = (lattice.prominence - PROMINENCE_ZERO) / (PROMINENCE_FULL - PROMINENCE_ZERO)
    confidence = float(np.clip(strength, 0, 1) * np.clip(coverage / FULL_COVERAGE, 0, 1))
    if lattice.two_d and not lattice.broad:  # 2 -> 0, SCREEN_PEAKS -> 1 (real: 25-66 peaks)
        confidence *= float(np.clip((len(lattice.peaks) - 2) / (SCREEN_PEAKS - 2), 0, 1))
    params = {
        "f1": _round(lattice.f1),
        "f2": _round(lattice.f2),
        "period": round(lattice.period, 4),
        "angle": round(lattice.angle, 2),
        "cell": round(lattice.cell, 4),
        "square": lattice.square,
        "broad": lattice.broad,
        "prominence": round(lattice.prominence, 2),
        "share": round(lattice.share, 3),
        "coverage": round(coverage, 3),
        "peaks": [[*_round(p.f), round(p.prominence, 2)] for p, _, _ in lattice.peaks],
    }
    am = False
    if lattice.two_d:
        region = None if coverage >= SCREEN_GLOBAL else present
        slope = None if lattice.broad else tone_slope(img, lattice, region)
        params["tone_slope"] = None if slope is None else round(slope, 3)
        # a smeared (local / irregular) screen cannot be one fixed pattern either
        am = lattice.broad or (slope is not None and slope < AM_SLOPE)
        params["am"] = am
    # The AM descreen blurs, so it keeps to the mask unless the screen is truly everywhere;
    # dividing out a fixed pattern is safe on the whole picture once it covers most of it.
    whole = SCREEN_GLOBAL if am else GLOBAL_COVERAGE
    mask = None if coverage >= whole else present
    return Detection(classify(lattice), params, confidence, mask)


def detect(img: np.ndarray) -> list[Detection]:
    """Every periodic pattern found (up to MAX_LATTICES), strongest lattice first."""
    img = img.astype(np.float64)
    # Spectra of an even size: a 2 px pattern then sits exactly on the Nyquist bin (in an odd
    # size it splits over two bins and loses half its height). Frequencies stay valid.
    height, width = img.shape[:2]
    even = img[: height - height % 2, : width - width % 2]
    peaks = find_peaks(even)
    signal = windowed(even)
    shape = even.shape[:2]
    avoid = np.array([p.f for p in peaks]).reshape(-1, 2)
    detections, cache = [], {}
    known = np.zeros((1, 2))  # every sum of lattice points found so far (0 included)
    offsets = np.zeros((0, 2))  # strongest points of the overlays found so far
    while peaks and len(detections) < MAX_LATTICES:
        found = known[np.hypot(known[:, 0], known[:, 1]) > 0]
        options = fit_lattices(peaks, signal, cache, offsets=offsets, known=found)
        if not options:
            break
        # Check the best few in the picture itself: a real overlay is there almost
        # everywhere. A mix of an overlay with the picture's own detail (scanlines x the
        # video's 2-px colour stripes) can explain more peaks, yet shows in 1/3 of the frame.
        measured = [(lattice, *presence(img, lattice, avoid)) for lattice in options]
        lattice, present, coverage = max(measured, key=lambda m: m[0].share * m[2])
        detection = _detection(lattice, present, coverage, img)
        detections.append(detection)
        # Two overlays multiply, so the spectrum also has peaks at SUMS of their frequencies
        # (scanlines 1/3 + a halftone peak looked like 2.24 px "scanlines"). Drop those too.
        offsets = np.vstack([offsets, low_order_points(lattice.f1, lattice.f2)])
        own = np.vstack([np.zeros((1, 2)), lattice_points(lattice.f1, lattice.f2)])
        combined = (known[:, None, :] + own[None, :, :]).reshape(-1, 2)
        known = np.unique(np.round(wrap(combined), 6), axis=0)
        peaks = [p for p in peaks if _bins(wrap(p.f - known), shape).min() > KNOWN_TOLERANCE]
    screen = _broad_screen(img, even, detections, avoid)
    if screen is None:
        return detections
    # Lines whose frequency is a point of that screen were the screen's own rows.
    points = wrap(lattice_points(screen.params["f1"], screen.params["f2"]))
    kept = [
        d
        for d in detections
        if d.params["f2"] is not None
        or _bins(wrap(np.array(d.params["f1"]) - points), shape).min() > BLOB_TOLERANCE
    ]
    return [*kept, screen]


def _broad_screen(img, even, detections: list, avoid: np.ndarray) -> Detection | None:
    """The broad pass: one screen from smeared peaks not explained by confident overlays.
    Skipped when a sharp screen was found: its far harmonics made a second, fake one."""
    if any(d.confident and d.params["f2"] is not None for d in detections):
        return None
    shape = even.shape[:2]
    known = [np.zeros((1, 2))]
    for d in detections:
        if d.confident:
            known.append(lattice_points(d.params["f1"], d.params["f2"]))
    known = np.vstack(known)
    blobs = [b for b in find_blobs(even) if _bins(wrap(b.f - known), shape).min() > BLOB_TOLERANCE]
    if len(blobs) < MIN_BLOBS:
        return None
    options = fit_lattices(blobs, windowed(even), {}, broad=True, known=known[1:])
    options = [o for o in options if len(o.peaks) >= MIN_BLOBS]
    if not options:
        return None
    every = np.vstack([avoid, np.array([b.f for b in blobs])])
    measured = [(lattice, *presence(img, lattice, every)) for lattice in options]
    lattice, present, coverage = max(measured, key=lambda m: m[0].share * m[2])
    return _detection(lattice, present, coverage, img)
