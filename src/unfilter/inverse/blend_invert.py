"""Undo colour blocks (inverse of blend_overlay / color_blend / grayscale_region boxes).

detect/regions cuts the picture into regions along block edges. Next to a shared edge both
regions show the same drawing (the edge cuts through it), each under its own blend, so the
strips just inside each side (STRIP px deep, 1 px skipped: JPEG) hold the same colours,
transformed. Then:

1. which region is untouched. The picture alone does not tell: on 100 real eva crops the
   largest coloured region was untouched 49 times in 75 (25 crops had none), the widest
   spread x size 52, and undoing from it made as many crops worse as better (27 / 26).
   So colours are only undone when the owner says which part is untouched (`untouched`,
   a point in it) or gives a reference picture; otherwise the fits are reported as
   suggestions and the picture keeps its colours (`guess=True` takes the largest coloured
   region anyway, for experiments);
2. from the reference outwards, each region's blend is fitted against its already-restored
   neighbours: multiply / screen / overlay / soft_light / normal + opacity / colour / gray,
   each with its colour and opacity, from PIXEL PAIRS mirrored across the edge (3-7 px apart:
   the same drawing, a different blend). A robust fit (soft L1) and a median misfit let the
   pairs that straddle something drawn on one side only drop out: a line drawn along an edge
   put dark pixels in one strip only and distribution fits gave up on 4 pictures in 6. Next
   to the told untouched region pairs gave 5.19 dE against 6.48 (oracle 2.70), on pictures
   the denoise stage (SCUNet) had cleaned. Grain still in the strips (SCUNet off: JPEG'd
   grain stays) tilts pair fits toward "normal + opacity" (eva, edges found: 9.29 vs 8.90
   dE), so a region whose strip still steps GRAINY along its edge is fitted from the strips'
   colour DISTRIBUTIONS (per-channel quantiles, plus chroma and luma) instead, as before. The
   reference-guided fit (below) matches distributions too: a nearby frame's pixels moved;
3. a region is changed only when it differs from its neighbours at all (MIN_CHANGE) and its
   best blend explains the difference far better than "no change" (at most GATE of the
   residual): lines through a clean picture or in-art panels that are no blend are left as
   they are. Regions are compared only against the reference and against regions restored
   with a tight fit (RELIABLE); one reachable only through others is left as it is. Last,
   the undo must make the edge vanish: the same rows just inside and just outside must match
   at least twice as well (SEAM; brightness only for gray). Distributions say which blend,
   neighbouring pixels say whether it was one;
4. undone per pixel: per-channel lookup tables (each blend is monotone in each channel),
   colour in closed form (it keeps the luma, so the luma says what the layer added), gray by
   undoing its lightening. Pixels whose change was squeezed below MIN_GAIN (dark tints,
   near-opaque layers) and every gray block go into lost_info_mask (those channels are not
   divided back out: that only blows up grain); gray and near-opaque blocks also into a
   "chroma_lost" detection, for color_transfer. A region whose layer all but covers it
   (median gain under WEAK_GAIN) is marked lost and left as it is.

With a reference picture of the same scene (--reference) that lines up with this one
(color_transfer.line_up), each region's blend is fitted against the reference's own pixels
at the same spots instead: that works when every region was recoloured (sample 2, where the
neighbour chain could only give colours relative to an edited region), and an undo is kept
only where it brings the region closer to the reference.

Stage: (img, report, reference=None) -> (img, report). Unconfident blocks are only noted.
"""

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

from unfilter.detect import regions
from unfilter.report import CONFIDENT, Detection, FilterReport
from unfilter.synth.base import MIN_GAIN
from unfilter.synth.color import lum, set_lum
from unfilter.synth.filters.blend_overlay import blend, blend_slope

STRIP = 4  # px deep on each side of an edge (8: the two strips' drawings differed more,
#   screen read as normal and every fit lost 1-7 dB)
SKIP = 1  # px next to the edge left out (JPEG blurs colour edges)
MIN_PIXELS = 150  # strip pixels a border needs to say anything
SAMPLE = 1500  # strip pixels used per side at most
QUANTILES = np.linspace(2, 98, 25)
GATE = 0.35  # best blend's residual / "no change" residual, at most, to act
GRAY = 0.015  # median chroma (max - min channel, 5 x 5 mean) below which a region is gray:
#   eva's gray blocks <= 0.010 through grain, coloured regions mostly >= 0.05. Measured over the
#   whole region: its border strips, a few px off, reached into the next block (sample 2's gray
#   block passed as coloured and became the untouched reference)
MIN_CHANGE = 0.003  # "no change" residual (mean squared quantile gap) below this: alike (an
#   untouched region next to a slightly off restored one read as a faint blend and got worse)
RELIABLE = 0.1  # a restored region is compared against only if its fit was this good
SEAM = 0.5  # the step across a region's border after undoing it / before, at most: undoing a
#   real block makes its edge vanish; a content boundary (an in-art panel) stays
CLIPPED = 0.2  # an undo that pushes this much more of a region to 0 or 1 is no undo: real
#   frames rarely clip (told the untouched part, gray metal came out neon green; on 100 eva
#   crops this cut the crops made worse 12 -> 7, the worst +15 -> +9 dE, the mean gain kept)
WEAK_GAIN = 0.3  # median gain of a region below this: the layer all but covers it, so it is
#   marked lost and left as it is (eva's blocks keep >= 0.37; undoing fits of 0.8-0.99 opacity
#   on in-art panels wrecked a clean frame, 14 dB)
CHANNEL_MODES = ("multiply", "screen", "overlay", "soft_light", "normal")
MODES = (*CHANNEL_MODES, "color", "gray")
FLEXIBLE = {"normal": 0.6, "soft_light": 0.6}  # these bend to fit almost any pair of strips
#   (on real eva crops "normal" won for multiply blocks and even for untouched regions), so they
#   win only when their residual is at most this share of the best other mode's
STARTS = ([0.6, 0.5, 0.5, 0.5], [0.9, 0.2, 0.2, 0.2], [0.4, 0.9, 0.9, 0.9])
PAIR_SCALE = 0.03  # soft L1: pairs further apart than this weigh less and less in a pair fit
PAIR_SAME = 0.02  # median pair difference below which two sides already match (an edge
#   through untouched content: the drawing 3-7 px apart)
PAIR_GATE = 0.2  # a pair fit's misfit / "no change" misfit, at most, to act. Blocks next to the
#   untouched region: median 0.054, 82% under 0.2; borders found on clean crops: 26% under
#   0.2, 58% under 0.35 (cel shadows look like multiply). Told on 100 eva crops (denoised,
#   edges found): 8.30 -> 8.19 dE, crops made worse 5 -> 2; 100 clean crops told a centre
#   point: changed 7 -> 2, worst 21.6 -> 26.7 dB (0.35: 8.14 dE but clean 4, worst 20.8)
SEAM_PERCENTILE = 30  # the seam check compares this percentile of the pairs' steps: a line
#   drawn on one side only spoils up to a third of them (the median for distribution fits)
GRAINY = 3 / 255  # median colour step from one strip pixel to the next along its edge from
#   which a region is fitted from distributions: eva strips 5.1 / 255 median (p10 3.5) as cut,
#   0.9 after SCUNet; clean crops' strips <= 2.5
STEP = 1e-3  # finite-difference step of the fits (colour's helpers round to float32)
GRID = np.linspace(0.0, 1.0, 1025, dtype=np.float32)


def forward(mode: str, theta, a: np.ndarray) -> np.ndarray:
    """The blend applied to original colours a (..., 3); theta = [opacity, r, g, b] (gray:
    [opacity, gray level] of the screen that lightens it, as eva_blocks does)."""
    a = np.asarray(a, dtype=np.float64)  # float32 hid the fit's tiny parameter steps
    if mode == "gray":
        level = lum(a)[..., None]
        return np.repeat(level + theta[0] * theta[1] * (1 - level), 3, axis=-1)
    opacity, colour = float(theta[0]), np.asarray(theta[1:4], dtype=np.float64)
    if mode == "color":
        return a + opacity * (set_lum(np.broadcast_to(colour, a.shape), lum(a)) - a)
    return a + opacity * (blend(mode, a, colour) - a)


def _features(pixels: np.ndarray) -> np.ndarray:
    """Per pixel: R, G, B, chroma (max - min) and luma; their quantiles describe a strip."""
    chroma = pixels.max(-1) - pixels.min(-1)
    return np.column_stack([pixels, chroma, lum(pixels)])


def _quantiles(pixels: np.ndarray) -> np.ndarray:
    return np.percentile(_features(pixels), QUANTILES, axis=0)


def _distance(pixels: np.ndarray, target_q: np.ndarray) -> float:
    return float(((_quantiles(pixels) - target_q) ** 2).mean())


def fit(source: np.ndarray, target: np.ndarray) -> tuple[str, np.ndarray, float]:
    """(mode, theta, ratio): the blend that turns the source strip's colours into the
    target's best, and its residual over the residual of "no change" ("same": the strips
    already match; "none": no blend helps)."""
    target_q = _quantiles(target)
    alike = _distance(source, target_q)
    if alike < MIN_CHANGE:
        return "same", np.zeros(4), 1.0
    # per-channel blends act on each channel's quantiles alone: fit on those (fast)
    source_c = np.percentile(source, QUANTILES, axis=0)
    target_c = target_q[:, :3]
    found: dict[str, tuple[np.ndarray, float]] = {}
    for mode in MODES:
        if mode in CHANNEL_MODES:

            def residual(theta, mode=mode):
                return (forward(mode, theta, source_c) - target_c).ravel()

        else:

            def residual(theta, mode=mode):
                return (_quantiles(forward(mode, theta, source)) - target_q).ravel()

        starts = STARTS if mode in CHANNEL_MODES else STARTS[:2]
        for start in starts if mode != "gray" else [s[:2] for s in STARTS[:2]]:
            low, high = np.zeros(len(start)), np.ones(len(start))
            theta = least_squares(
                residual, start, bounds=(low, high), diff_step=STEP, max_nfev=80
            ).x
            distance = _distance(forward(mode, theta, source), target_q)
            if mode not in found or distance < found[mode][1]:
                found[mode] = (theta, distance)
    plain = min((m for m in found if m not in FLEXIBLE), key=lambda m: found[m][1])
    mode = plain
    for flexible, share in FLEXIBLE.items():
        if found[flexible][1] < share * found[mode][1]:
            mode = flexible
    theta, distance = found[mode]
    if distance >= alike:
        return "none", np.zeros(4), 1.0
    return mode, theta, distance / alike


def _misfit(predicted: np.ndarray, target: np.ndarray) -> float:
    """Median colour distance over pixel pairs: the half that disagrees most does not count."""
    return float(np.median(np.sqrt(((predicted - target) ** 2).sum(-1))))


def fit_pairs(source: np.ndarray, target: np.ndarray) -> tuple[str, np.ndarray, float]:
    """(mode, theta, ratio) like fit(), from pixel PAIRS: source[k] and target[k] sit mirrored
    across an edge. Least squares with a soft L1 loss (PAIR_SCALE), modes compared by median
    misfit, ratio = that misfit / the misfit of "no change"."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    alike = _misfit(source, target)
    if alike < PAIR_SAME:
        return "same", np.zeros(4), 1.0
    found: dict[str, tuple[np.ndarray, float]] = {}
    for mode in MODES:
        starts = STARTS if mode in CHANNEL_MODES else STARTS[:2]
        for start in starts if mode != "gray" else [s[:2] for s in STARTS[:2]]:

            def residual(theta, mode=mode):
                return (forward(mode, theta, source) - target).ravel()

            theta = least_squares(
                residual,
                start,
                bounds=(np.zeros(len(start)), np.ones(len(start))),
                loss="soft_l1",
                f_scale=PAIR_SCALE,
                diff_step=STEP,
                max_nfev=80,
            ).x
            misfit = _misfit(forward(mode, theta, source), target)
            if mode not in found or misfit < found[mode][1]:
                found[mode] = (theta, misfit)
    mode = min((m for m in found if m not in FLEXIBLE), key=lambda m: found[m][1])
    for flexible, share in FLEXIBLE.items():
        if found[flexible][1] < share * found[mode][1]:
            mode = flexible
    theta, misfit = found[mode]
    if misfit >= alike:
        return "none", np.zeros(4), 1.0
    return mode, theta, misfit / alike


def _undo(mode: str, theta, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(original colours, lost, median gain) for edited colours y (N, 3). Where the blend
    squeezed a channel below MIN_GAIN, dividing it back out would only blow up grain and JPEG
    (a white screen at 0.9 turned into coloured noise): that channel keeps its value, the
    pixel is lost."""
    if mode == "gray":
        shade = y.mean(-1, keepdims=True)
        lift = theta[0] * theta[1]
        level = np.clip((shade - lift) / max(1 - lift, 1e-3), 0, 1)
        return np.repeat(level, 3, axis=-1), np.ones(len(y), dtype=bool), 1 - lift
    opacity, colour = float(theta[0]), np.asarray(theta[1:4], dtype=np.float32)
    if mode in ("color", "normal") and 1 - opacity < MIN_GAIN:
        # the layer covers it: colour keeps the brightness underneath (gray), normal nothing
        out = np.repeat(lum(y)[:, None], 3, axis=-1) if mode == "color" else y.copy()
        return out, np.ones(len(y), dtype=bool), 1 - opacity
    if mode == "color":
        layer = set_lum(np.broadcast_to(colour, y.shape), lum(y))
        out = np.clip((y - opacity * layer) / (1 - opacity), 0, 1)
        return out, np.zeros(len(y), dtype=bool), 1 - opacity
    out = y.copy()
    lost = np.zeros(len(y), dtype=bool)
    gains = []
    for c in range(3):
        curve = GRID + opacity * (blend(mode, GRID, colour[c]) - GRID)
        curve = np.maximum.accumulate(curve)  # monotone, so the lookup inverts it
        back = np.interp(y[:, c], curve, GRID)
        gain = (1 - opacity) + opacity * blend_slope(mode, back, colour[c])
        out[:, c] = np.where(gain < MIN_GAIN, y[:, c], back)
        lost |= gain < MIN_GAIN
        gains.append(gain)
    return out, lost, float(np.median(np.concatenate(gains)))


def _borders(cut: np.ndarray, lines: list[dict]) -> dict[tuple[int, int], tuple]:
    """{(a, b): (flat indices in a, flat indices in b)} of the strips along shared edges."""
    height, width = cut.shape
    flat = np.arange(height * width).reshape(height, width)
    found: dict[tuple[int, int], tuple[list, list]] = {}
    for line in lines:
        vertical = line["axis"] == "v"
        labels_, index = (cut, flat) if vertical else (cut.T, flat.T)
        rows = np.arange(max(line["start"], 0), min(line["stop"], labels_.shape[0]))
        pos = line["pos"]
        if not 0 < pos < labels_.shape[1] or len(rows) == 0:
            continue
        here, there = labels_[rows, pos - 1], labels_[rows, pos]
        for depth in range(1 + SKIP, STRIP + 1):
            if pos - depth < 0 or pos + depth - 1 >= labels_.shape[1]:
                break
            ok = (
                (here != there)
                & (labels_[rows, pos - depth] == here)
                & (labels_[rows, pos + depth - 1] == there)
            )
            for a, b, i, j in zip(
                here[ok],
                there[ok],
                index[rows[ok], pos - depth],
                index[rows[ok], pos + depth - 1],
                strict=True,
            ):
                key = (int(a), int(b)) if a < b else (int(b), int(a))
                side_a, side_b = found.setdefault(key, ([], []))
                (side_a if a < b else side_b).append(int(i))
                (side_b if a < b else side_a).append(int(j))
    return {k: (np.array(a), np.array(b)) for k, (a, b) in found.items() if len(a) >= MIN_PIXELS}


def _sample(indices: np.ndarray) -> np.ndarray:
    if len(indices) <= SAMPLE:
        return indices
    return indices[np.linspace(0, len(indices) - 1, SAMPLE).astype(int)]


def _chroma(img: np.ndarray, cut: np.ndarray) -> np.ndarray:
    """Median chroma of every region, over 5 x 5 means (grain gives each channel its own
    noise: colour that is not there)."""
    smooth = ndimage.uniform_filter(img.astype(np.float32), (5, 5, 1))
    chroma = (smooth.max(-1) - smooth.min(-1)).ravel()
    labels_ = cut.ravel()
    return np.array([float(np.median(chroma[labels_ == k])) for k in range(int(cut.max()) + 1)])


def _reference(chroma: np.ndarray, cut: np.ndarray, borders: dict) -> int:
    """The region taken as untouched: the largest one with colour (a gray block's colour is
    gone). Edits recolour parts of a picture, and eva's untouched cells merge into one region:
    on real eva crops the largest coloured region was untouched 15 times in 21, trying each as
    the reference and keeping the best-explained 10 in 21 (four-parameter blends explain an
    edited reference's neighbours nearly as well), the widest spread of hues 13."""
    bordering = {k for pair in borders for k in pair}
    areas = np.bincount(cut.ravel())
    coloured = [k for k in bordering if chroma[k] >= GRAY] or list(bordering)
    return max(coloured, key=lambda k: areas[k])


def _clipped(pixels: np.ndarray) -> float:
    """Share of pixels with a channel at 0 or 1."""
    return float(((pixels <= 0.004) | (pixels >= 0.996)).any(axis=-1).mean())


def _seamless(mode: str, theta, mine: np.ndarray, theirs: np.ndarray, percentile=50) -> bool:
    """True when undoing the blend on this region's side of the border (pixels `mine`, row by
    row next to `theirs`, already restored) cuts the step across it at least to SEAM, read at
    this percentile of the pairs' steps."""
    undone = _undo(mode, theta, mine)[0]
    if mode == "gray":  # its colour is gone either way: compare the brightness
        mine, undone, theirs = lum(mine)[:, None], lum(undone)[:, None], lum(theirs)[:, None]
    before = float(np.percentile(((mine - theirs) ** 2).sum(-1), percentile))
    after = float(np.percentile(((undone - theirs) ** 2).sum(-1), percentile))
    return after <= SEAM * before


def _grainy(strip: np.ndarray) -> bool:
    """Whether a strip (pixels in order along its edge) still has grain: its median colour step
    from one pixel to the next is GRAINY or more."""
    steps = np.sqrt((np.diff(strip, axis=0) ** 2).sum(-1))
    return bool(len(steps) and np.median(steps) >= GRAINY)


def _settle(pixels: np.ndarray, cut: np.ndarray, borders: dict, root: int) -> tuple:
    """Every region undone from `root` outwards: (restored, lost, chroma_lost, fits)."""
    count = int(cut.max()) + 1
    restored = pixels.copy()
    lost = np.zeros(len(pixels), dtype=bool)
    chroma_lost = np.zeros(len(pixels), dtype=bool)
    fits = {root: {"id": root, "mode": "reference"}}
    sources = {root}  # settled regions whose colours can be trusted to compare against
    while len(fits) < count:
        # next: the region with the longest border to trusted settled regions (fitted against
        # a restored gray block, or a loosely fitted one, untouched regions read as colour
        # blocks and lost 12 dE); one reached only through untrusted ones is left as it is
        options: dict[int, tuple[list, list]] = {}
        for (a, b), (side_a, side_b) in borders.items():
            for here, there, mine, theirs in ((a, b, side_a, side_b), (b, a, side_b, side_a)):
                if there in sources and here not in fits:
                    old = options.get(here, ([], []))
                    options[here] = (old[0] + [theirs], old[1] + [mine])
        if not options:  # cut off from everything settled: left as it is
            for k in range(count):
                fits.setdefault(k, {"id": k, "mode": "none"})
            break
        region = max(options, key=lambda k: sum(len(s) for s in options[k][1]))
        theirs, mine = np.concatenate(options[region][0]), np.concatenate(options[region][1])
        # theirs[k] and mine[k] are a pair, row by row across the edge (see _borders); with
        # grain still in the strip, the strips' distributions fit better
        grainy = _grainy(pixels[mine])
        fitter, gate, percentile = (
            (fit, GATE, 50) if grainy else (fit_pairs, PAIR_GATE, SEAM_PERCENTILE)
        )
        mode, theta, ratio = fitter(restored[_sample(theirs)], pixels[_sample(mine)])
        entry = {"id": region, "mode": "none", "residual": round(ratio, 3)}
        entry["fit"] = "strips" if grainy else "pairs"
        blended = mode not in ("none", "same") and ratio <= gate
        if mode == "same":
            entry["mode"] = "same"
            sources.add(region)  # alike its trusted neighbours: untouched, so trusted too
        elif blended and not _seamless(mode, theta, pixels[mine], restored[theirs], percentile):
            entry["mode"] = "seam"  # undoing it left the edge: no block edge there
        elif blended:
            inside = np.flatnonzero(cut.ravel() == region)
            undone, gone, gain = _undo(mode, theta, pixels[inside])
            if mode != "gray" and _clipped(undone) > _clipped(pixels[inside]) + CLIPPED:
                entry["mode"] = "clipped"  # no real frame looks like that: left as it is
                fits[region] = entry
                continue
            if gain < WEAK_GAIN and mode in CHANNEL_MODES:  # all but covered: marked, not
                # undone (a colour block keeps its brightness whole: only the MIN_GAIN rule)
                lost[inside] = True
                entry |= {"mode": "covered", "by": mode, "opacity": round(float(theta[0]), 3)}
                fits[region] = entry
                continue
            restored[inside] = undone
            lost[inside] |= gone
            covered = mode in ("normal", "color") and 1 - theta[0] < MIN_GAIN
            if mode == "gray" or covered:
                chroma_lost[inside] = True
            elif ratio <= RELIABLE:
                sources.add(region)
            entry |= {"mode": mode, "opacity": round(float(theta[0]), 3)}
            entry["color"] = [
                round(float(v), 3) for v in (theta[1:4] if mode != "gray" else [theta[1]] * 3)
            ]
        fits[region] = entry
    return restored, lost, chroma_lost, fits


def _guided(pixels: np.ndarray, cut: np.ndarray, aligned: np.ndarray) -> tuple:
    """Every region fitted against the lined-up reference at the same pixels: (restored,
    lost, chroma_lost, fits)."""
    restored = pixels.copy()
    lost = np.zeros(len(pixels), dtype=bool)
    chroma_lost = np.zeros(len(pixels), dtype=bool)
    fits = {}
    labels_ = cut.ravel()
    for region in range(int(cut.max()) + 1):
        inside = np.flatnonzero(labels_ == region)
        entry = {"id": region, "mode": "none"}
        fits[region] = entry
        if len(inside) < MIN_PIXELS:
            continue
        chosen = _sample(inside)
        mode, theta, ratio = fit(aligned[chosen], pixels[chosen])
        entry["residual"] = round(ratio, 3)
        if mode == "same":
            entry["mode"] = "same"
            continue
        if mode not in MODES or ratio > GATE:
            continue
        undone, gone, gain = _undo(mode, theta, pixels[inside])
        near, there, now = pixels[inside], aligned[inside], undone
        if mode == "gray":  # its colour is gone either way: compare the brightness
            near, there, now = lum(near)[:, None], lum(there)[:, None], lum(now)[:, None]
        before = float(((near - there) ** 2).sum(-1).mean())
        after = float(((now - there) ** 2).sum(-1).mean())
        if after >= before:
            entry["mode"] = "further"  # undoing it moved it away from the reference
            continue
        if gain < WEAK_GAIN and mode in CHANNEL_MODES:
            lost[inside] = True
            entry |= {"mode": "covered", "by": mode, "opacity": round(float(theta[0]), 3)}
            continue
        restored[inside] = undone
        lost[inside] |= gone
        if mode == "gray" or (mode in ("normal", "color") and 1 - theta[0] < MIN_GAIN):
            chroma_lost[inside] = True
        entry |= {"mode": mode, "opacity": round(float(theta[0]), 3)}
        entry["color"] = [
            round(float(v), 3) for v in (theta[1:4] if mode != "gray" else [theta[1]] * 3)
        ]
    return restored, lost, chroma_lost, fits


def _describe(fit_: dict) -> str:
    if fit_["mode"] == "reference":
        return "taken as untouched"
    if fit_["mode"] == "same":
        return "alike its neighbours: untouched"
    if fit_["mode"] == "none":
        residual = fit_.get("residual")
        return "no blend explains it" + ("" if residual is None else f" (residual {residual:.2f})")
    if fit_["mode"] == "gray-lost":
        return "gray: its colour is gone, marked lost (brightness left as it is)"
    if fit_["mode"] == "clipped":
        return "undoing the best blend pushed it to black / white: not a block, left as is"
    if fit_["mode"] == "further":
        return "undoing the best blend moved it away from the reference: left as is"
    if fit_["mode"] == "seam":
        return "undoing the best blend left its edge: not a block, left as is"
    if fit_["mode"] == "covered":
        return f"all but covered ({fit_['by']} x {fit_['opacity']:.2f}): marked lost, left as is"
    colour = ", ".join(f"{c:.2f}" for c in fit_["color"])
    found = f"{fit_['mode']} [{colour}] x {fit_['opacity']:.2f}"
    return found if fit_.get("applied", True) else f"looks like {found} (not undone)"


def apply(
    img: np.ndarray,
    report: FilterReport,
    reference: np.ndarray | None = None,
    untouched: tuple[int, int] | None = None,
    guess: bool = False,
) -> tuple[np.ndarray, FilterReport]:
    """reference: a picture of the same scene; untouched: (x, y) of a point in a part of the
    picture the owner knows is untouched; guess: take the largest coloured region as
    untouched without being told (see the module docstring for how often that is right)."""
    detection = report.find("color_blocks")
    if detection is None:
        return img, report
    lines = detection.params["lines"]
    if not detection.confident:
        note = (
            f"blocks: {len(lines)} possible block edge(s) but confidence "
            f"{detection.confidence:.2f} < {CONFIDENT}; not undone"
        )
        return img, report.with_note(note)
    cut = regions.labels(img.shape, lines)
    pixels = img.reshape(-1, 3).astype(np.float32)
    borders = _borders(cut, lines)
    if not borders:
        return img, report.with_note("blocks: regions found but no border long enough to read")
    chroma = _chroma(img, cut)
    aligned, match = (None, 0.0)
    if reference is not None:
        from unfilter.match import line_up

        aligned, match = line_up(reference, img)
    if aligned is not None:
        root = -1
        guide = aligned.reshape(-1, 3).astype(np.float32)
        restored, lost, chroma_lost, fits = _guided(pixels, cut, guide)
        report = report.with_note(
            f"blocks: fitted against the reference, which lines up with the picture "
            f"(match {match:.2f})"
        )
    else:
        bordering = {k for pair in borders for k in pair}
        told = None
        if untouched is not None:
            x, y = untouched
            if 0 <= y < cut.shape[0] and 0 <= x < cut.shape[1]:
                told = int(cut[y, x])
            if told is None or told not in bordering or chroma[told] < GRAY:
                report = report.with_note(
                    f"blocks: the point {untouched} is not in a coloured block region; "
                    "nothing taken as untouched"
                )
                told = None
        root = told if told is not None else _reference(chroma, cut, borders)
        restored, lost, chroma_lost, fits = _settle(pixels, cut, borders, root)
        if told is not None:
            report = report.with_note(f"blocks: region {root} taken as untouched, as told")
        elif not guess:  # suggestions only: which region is untouched is not known
            restored, lost, chroma_lost = pixels.copy(), lost & False, chroma_lost & False
            for entry in fits.values():
                if entry["mode"] in MODES:
                    entry["applied"] = False
                elif entry["mode"] == "covered":
                    entry["mode"] = "none"
            report = report.with_note(
                "blocks: which region is untouched cannot be told from the picture alone "
                "(on eva crops a guess was right 2 times in 3 and made as many pictures worse "
                "as better), so colours are left as they are. Pass --untouched X Y (a point "
                f"in a part you know is untouched) or --reference. Fits below assume region "
                f"{root} is untouched"
            )
    # a region gray inside next to coloured ones lost its colour, whatever its fit said
    # (sample 2's gray block missed the gate by 0.01 and was not even marked), and whether or not
    # its fit was applied (dropped as a suggestion, 30 gray blocks in 80 eva crops went unmarked)
    bordering = {k for pair in borders for k in pair}
    if any(chroma[k] >= GRAY for k in bordering):
        for k in bordering:
            fit = fits.get(k, {"id": k})
            undone_as_gray = fit.get("mode") == "gray" and fit.get("applied", True)
            if chroma[k] < GRAY and not undone_as_gray:
                inside = cut.ravel() == k
                restored[inside] = pixels[inside]  # whatever another mode did to it, undone
                lost[inside] = chroma_lost[inside] = True
                fits[k] = fit | {"mode": "gray-lost", "applied": True}
    height, width = img.shape[:2]
    for k, entry in fits.items():
        ys, xs = np.nonzero(cut == k)
        entry["bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    out = np.clip(restored.reshape(img.shape), 0, 1).astype(np.float32)
    record = Detection(
        "block_fits",
        {"reference": root, "regions": sorted(fits.values(), key=lambda f: f["id"])},
        detection.confidence,
    )
    report = report.with_detection(record)
    for entry in sorted(fits.values(), key=lambda f: f["id"]):
        report = report.with_note(
            f"blocks: region {entry['id']} {entry['bbox']}: {_describe(entry)}"
        )
    if chroma_lost.any():
        mask = chroma_lost.reshape(height, width)
        report = report.with_detection(Detection("chroma_lost", {}, 1.0, mask=mask))
    # a gray block marked lost counts: color_transfer can paint it
    changed = any(
        f["mode"] in (*MODES, "gray-lost") and f.get("applied", True) for f in fits.values()
    )
    if not changed and lost.any():  # only covered regions: nothing to undo, but say so
        return img, report.with_lost(lost.reshape(height, width))
    if not changed:
        return img, report
    return out, report.with_lost(lost.reshape(height, width)).with_stage("blocks")
