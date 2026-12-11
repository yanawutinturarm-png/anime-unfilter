"""Bands of rows slid sideways (glitch bars), found from the jumps at their edges.

Neighbouring rows of a picture are nearly the same, so row r against the row above lines up
at shift 0 (or 1-3 px along slanted lines). Where a glitch band starts, row r has moved by
the band's shift s; where it ends, by -s. So:

1. cross-correlate each row's horizontal gradient with the row above's, every shift at once
   through the FFT (gradient along x only: a 3 x 3 Sobel mixes neighbouring rows and
   smeared the jump; a median of many rows let tall bands and slanted lines pull it off);
2. edge candidates: rows whose best big shift (|s| >= MIN_SHIFT) beats every small one by
   CAND_GAIN. Slanted texture drifts by the same few px row after row: a candidate whose
   neighbours jump alike is texture (a band's edge is one row; two in a resized picture);
3. pair candidates +s / -s within MAX_HEIGHT rows, the pair both edges back most strongly
   first, at the shift they agree on best (each edge's own peak can be 1-2 px off, and
   bands of 21 and 22 px next to each other paired with each other's edges otherwise). A
   strong edge left over looks for its partner at -s among all rows (one edge is often
   weak: the rows there change a lot); a strong lone edge near the top or bottom is a band
   running off the picture.

Bands of all three channels are found on the colour gradient (the channels' correlations
summed, so a channel that is flat there cannot hide the band); one a channel contradicts
(it lines up better unshifted) is left to the per-channel passes, which find one-channel
bands. Overlapping bands add up: inside both, a row moved by the sum (see offsets()).

A Viterbi path over every row's offset (all edges explained at once) was tried and lost:
95% -> 93% of visibly shifted rows on fresh fixtures, more false rows, 3x slower.
"""

import numpy as np

from unfilter.report import CONFIDENT, Detection

MAX_SHIFT = 90  # px searched each way (glitch_bars moves up to 80)
SHIFTS = np.arange(-MAX_SHIFT, MAX_SHIFT + 1)
MIN_SHIFT = 4  # px; glitch_bars moves >= 4, slanted line art drifts 1-3 px a row
SMALL = np.abs(SHIFTS) < MIN_SHIFT
CAND_PEAK, CAND_GAIN = 0.15, 0.12  # a candidate edge: correlation at its shift, and over small
STRONG_GAIN = 0.3  # one edge of every band is at least this clear
PARTNER_PEAK, PARTNER_GAIN = 0.12, 0.1  # the other edge, looked for at its known shift
TOLERANCE = 2  # px between a band's +s and -s edges
MAX_HEIGHT = 80  # rows between a band's two edges at most (bars are <= 60)
MIN_HEIGHT = 3  # rows; bars are >= 4, and a 1-row "band" in the dark was noise
NOISE = 1 / 255  # gradient per pixel the normalisation adds as energy, so near-empty rows
#   (8-bit banding in a sky, noise in the dark) stop correlating at 1 by chance: 90 clean
#   real pictures 7 with bands (3 acted on) -> 2 (none acted on); 2/255 cost one-channel
#   bars in dark scenes 98% -> 84% of their rows, 1/255 94%
EDGE_GAIN = 0.45  # a band running off the picture has one edge: it must be clearer...
LONE_REACH = 60  # ...and within a bar's height of the border (further in it is a band
#   whose other edge was missed: shifting rows up to the border would move unshifted rows)
CONTRADICT = 0.1  # a channel lining up this much better unshifted at the edges did not move
CHANNELS = ("r", "g", "b")


def _gradient(channel: np.ndarray) -> np.ndarray:
    grad = np.zeros(channel.shape, dtype=np.float64)
    grad[:, 1:-1] = channel[:, 2:] - channel[:, :-2]  # along x only: rows stay apart
    return grad


def _products(grad: np.ndarray) -> tuple[np.ndarray, ...]:
    """Correlation parts of every row after the first with the row above it, for every shift
    s in SHIFTS: (circular, linear, above, below, above_overlap, below_overlap).

    circular[r, k] = sum_x row[x] * above[(x - s) mod W]: a band whose fill wrapped lines up
    in full. linear: the same without wrapping, with the energies of just the overlapping
    parts: a band whose strip was filled (black / smear) lines up only there, and the
    filled strip (a third of a 256 px row at 80 px) dragged a whole-row normalisation down."""
    height, width = grad.shape
    n = width if width > 2 * MAX_SHIFT else 2 * width
    circular = _cross(grad, n)[:, SHIFTS % n]
    linear = _cross(grad, 2 * width)[:, SHIFTS % (2 * width)]
    power = np.zeros((height, width + 1))
    power[:, 1:] = np.cumsum(grad**2, axis=1)  # power[r, x] = energy of row r left of x
    total = power[:, -1] + NOISE**2 * width
    lo = np.clip(SHIFTS, 0, width)  # the row's overlap is [lo, hi), the above's [lo-s, hi-s)
    hi = np.clip(width + SHIFTS, 0, width)
    floor = NOISE**2 * (hi - lo)  # per overlap width
    row_part = power[1:, hi] - power[1:, lo] + floor
    above_part = power[:-1, hi - SHIFTS] - power[:-1, lo - SHIFTS] + floor
    return circular, linear, total[:-1], total[1:], above_part, row_part


def _cross(grad: np.ndarray, n: int) -> np.ndarray:
    spectrum = np.fft.rfft(grad[1:], n=n) * np.conj(np.fft.rfft(grad[:-1], n=n))
    return np.fft.irfft(spectrum, n=n)


def _correlation(parts: list[tuple]) -> np.ndarray:
    """(H, len(SHIFTS)) normalised correlation of each row with the row above (row 0: zeros),
    of one channel or of several taken together (the colour gradient as a vector): the
    better of the circular one and the one over the overlap only."""
    circular, linear, above, below, above_part, below_part = (
        sum(p[i] for p in parts) for i in range(6)
    )
    whole = circular / (np.sqrt(above * below)[:, None] + 1e-12)
    overlap = linear / (np.sqrt(above_part * below_part) + 1e-12)
    out = np.zeros((circular.shape[0] + 1, len(SHIFTS)))
    out[1:] = np.maximum(whole, overlap)
    return out


def correlation(img: np.ndarray, channel: int | None = None) -> np.ndarray:
    """Row-to-row correlation of one channel, or of the colour gradient (channel None)."""
    channels = range(3) if channel is None else [channel]
    return _correlation([_products(_gradient(img[..., c].astype(np.float64))) for c in channels])


def _at(corr: np.ndarray, row: int, shift: int, spread: int = TOLERANCE) -> tuple[float, int]:
    """(best correlation, its shift) of `row` within `spread` px of `shift`."""
    lo, hi = max(shift - spread, -MAX_SHIFT), min(shift + spread, MAX_SHIFT)
    window = corr[row, lo + MAX_SHIFT : hi + MAX_SHIFT + 1]
    k = int(np.argmax(window))
    return float(window[k]), lo + k


def candidates(corr: np.ndarray) -> dict[int, tuple[int, float]]:
    """{row: (jump, gain)} of rows that look like a band's edge."""
    rest = corr[:, SMALL].max(axis=1)  # how well the row lines up unshifted (or slanted)
    big = np.where(SMALL, -np.inf, corr)
    best = np.argmax(big, axis=1)
    rows = np.arange(len(corr))
    peak = corr[rows, best]
    jump, gain = SHIFTS[best], peak - rest
    anything = SHIFTS[np.argmax(corr, axis=1)]  # each row's best shift of all
    found = {}
    for row in np.flatnonzero((peak >= CAND_PEAK) & (gain >= CAND_GAIN)):
        if row == 0:
            continue
        near = [r for r in range(row - 2, row + 3) if r != row and 0 < r < len(corr)]
        alike = [
            r for r in near if abs(anything[r] - jump[row]) <= 1 and corr[r].max() >= CAND_PEAK
        ]
        if len(alike) >= 2:  # three rows jumping alike: slanted or repeating texture
            continue
        if any(abs(r - row) == 1 and gain[r] > gain[row] for r in alike):
            continue  # a resized picture blends the edge over two rows: keep the clearer
        found[int(row)] = (int(jump[row]), float(gain[row]))
    return found


def _confidence(gains: list[float]) -> float:
    """Edge gains -> 0..1. Two edges: the clearer 0.35 and the other 0.1 make 0.5; one edge
    (a band off the picture) needs 0.45."""
    if len(gains) == 1:
        return float(np.clip((gains[0] - 0.3) / 0.3, 0, 1))
    strong, weak = max(gains), min(gains)
    return float(np.clip((strong - 0.2) / 0.3, 0, 1) * np.clip(weak / 0.2 + 0.5, 0, 1))


def _gain(maps: list, rests: list, row: int, shift: int) -> float:
    """How much better `row` lines up moved by `shift` than unshifted, in the map that shows
    it best (the colour pass also looks per channel: an edge may show in one channel only)."""
    if not MIN_SHIFT <= abs(shift) <= MAX_SHIFT:
        return -1.0
    return max(float(m[row, shift + MAX_SHIFT] - r[row]) for m, r in zip(maps, rests, strict=True))


def _band(maps: list, rests: list, top: int, bottom: int, guess: int) -> tuple[dict, float]:
    """(band, evidence): rows top..bottom-1 moved by the shift near `guess` both edges agree
    on best; evidence = the edges' gains summed."""
    height = len(maps[0])
    best = None
    for shift in range(guess - TOLERANCE, guess + TOLERANCE + 1):
        gains = []
        if top > 0:
            gains.append(_gain(maps, rests, top, shift))
        if bottom < height:
            gains.append(_gain(maps, rests, bottom, -shift))
        if best is None or sum(gains) > sum(best[1]):
            best = (shift, gains)
    shift, gains = best
    band = {"top": top, "bottom": bottom, "shift": shift, "confidence": _confidence(gains)}
    return band | {"gains": gains}, sum(gains)


def bands(corr: np.ndarray, support: list | None = None, taken: set | None = None) -> list[dict]:
    """[{top, bottom, shift, confidence}] found in one correlation map; rows top..bottom-1.

    support: more maps the weaker edge may show in; taken: rows already explained."""
    height = len(corr)
    maps = [corr, *(support or [])]
    rests = [m[:, SMALL].max(axis=1) for m in maps]
    found = {r: v for r, v in candidates(corr).items() if r not in (taken or set())}
    rows = sorted(found)
    pairs = []
    for i, a in enumerate(rows):
        for b in rows[i + 1 :]:
            if b - a > MAX_HEIGHT:
                break
            if b - a < MIN_HEIGHT:
                continue
            # the band's shift as either edge saw it (a row may peak at a wrong shift and
            # still line up at the right one: 57 peaked at -70, the band was -54)
            for guess in {found[a][0], -found[b][0]}:
                band, evidence = _band(maps, rests, a, b, guess)
                gains = sorted(band.pop("gains"))
                if gains[0] >= PARTNER_GAIN and gains[1] >= STRONG_GAIN:
                    pairs.append((-evidence, a, b, band))
    used, out = set(taken or ()), []
    for _, a, b, band in sorted(pairs, key=lambda p: p[0]):
        if a not in used and b not in used:
            used |= {a, b}
            out.append(band)
    leftover = sorted((r for r in found if r not in used), key=lambda r: -found[r][1])
    for edge in leftover:
        jump, gain = found[edge]
        if gain < STRONG_GAIN or edge in used:
            continue
        partner = _partner(maps, rests, edge, jump, used)
        if partner is not None:
            top, bottom = sorted((edge, partner))
            used |= {edge, partner}
            out.append(_band(maps, rests, top, bottom, jump if top == edge else -jump)[0])
        elif gain >= EDGE_GAIN and height - edge <= LONE_REACH:
            used.add(edge)
            out.append(_band(maps, rests, edge, height, jump)[0])
        elif gain >= EDGE_GAIN and edge <= LONE_REACH:
            used.add(edge)
            out.append(_band(maps, rests, 0, edge, -jump)[0])
    for band in out:
        band.pop("gains", None)
    return out


def _partner(maps: list, rests: list, edge: int, jump: int, used: set) -> int | None:
    """The row within MAX_HEIGHT of `edge` that best jumps back by -jump, if any does."""
    best, best_gain = None, PARTNER_GAIN
    for row in range(max(1, edge - MAX_HEIGHT), min(len(maps[0]), edge + MAX_HEIGHT + 1)):
        if abs(row - edge) < MIN_HEIGHT or row in used:
            continue
        for m, r in zip(maps, rests, strict=True):
            peak, _ = _at(m, row, -jump)
            if peak >= PARTNER_PEAK and peak - r[row] >= best_gain:
                best, best_gain = row, peak - r[row]
    return best


def _contradicts(corr: np.ndarray, band: dict) -> bool:
    """True when this channel lines up better unshifted at the band's edges: it did not move."""
    margins = []
    for row, jump in ((band["top"], band["shift"]), (band["bottom"], -band["shift"])):
        if 0 < row < len(corr):
            margins.append(corr[row, SMALL].max() - _at(corr, row, jump, 1)[0])
    return bool(margins) and float(np.mean(margins)) > CONTRADICT


def _shares_edge(a: dict, b: dict) -> bool:
    edges_a = {a["top"], a["bottom"]}
    edges_b = {b["top"], b["bottom"]}
    near = any(abs(x - y) <= 1 for x in edges_a for y in edges_b)
    return near and abs(a["shift"] - b["shift"]) <= TOLERANCE


def detect(img: np.ndarray) -> Detection | None:
    """A "glitch_bars" Detection listing its bands, or None when no band was found."""
    parts = [_products(_gradient(img[..., c].astype(np.float64))) for c in range(3)]
    per_channel = [_correlation([p]) for p in parts]

    def moved_all(band: dict) -> bool:
        return not any(_contradicts(corr, band) for corr in per_channel)

    found = [
        band | {"channel": "all"}
        for band in bands(_correlation(parts), support=per_channel)
        if moved_all(band)
    ]
    for c, corr in enumerate(per_channel):
        taken = {
            row + d
            for band in found
            if band["channel"] == "all"
            for row in (band["top"], band["bottom"])
            for d in (-1, 0, 1)
        }
        for band in bands(corr, taken=taken):
            if any(_shares_edge(band, b) for b in found if b["channel"] in ("all", CHANNELS[c])):
                continue
            # no channel says it stayed (a flat one cannot tell): an all band seen in one
            found.append(band | {"channel": "all" if moved_all(band) else CHANNELS[c]})
    if not found:
        return None
    for band in found:
        band["confidence"] = round(band["confidence"], 3)
    found.sort(key=lambda b: (b["top"], b["channel"]))
    return Detection("glitch_bars", {"bands": found}, max(b["confidence"] for b in found))


def offsets(detection: Detection | None, height: int, confident_only: bool = False) -> np.ndarray:
    """(height, 3) shift of every row and channel; overlapping bands add up."""
    out = np.zeros((height, 3), dtype=int)
    if detection is None:
        return out
    for band in detection.params["bands"]:
        if confident_only and band["confidence"] < CONFIDENT:
            continue
        channels = [0, 1, 2] if band["channel"] == "all" else [CHANNELS.index(band["channel"])]
        for c in channels:
            out[band["top"] : band["bottom"], c] += band["shift"]
    return out
