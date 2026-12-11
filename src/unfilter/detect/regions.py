"""Axis-aligned colour blocks (sample 2, eva_blocks): straight lines where one side of the
picture is a colour transform of the other, and the regions those lines cut out.

A block's edge cuts THROUGH the picture: the same content continues across it, recoloured.
So, for every boundary between two neighbouring columns (rows: the same, transposed):

1. the step |R - L|^2 between the pixels just right and just left of it (1 px skipped each
   side: JPEG blurs colour edges; every pixel first averaged with the ALONG pixels above and
   below it, along the boundary: grain is new in every pixel, a block's step is the same all
   along, and sample 2's grain was as large as its eye block's step), against the change
   over the same distance on either side
   (|L - L'|^2, |R - R'|^2, AWAY px further out). A block's edge steps only AT the boundary;
   soft shading, or a ring crossing the boundary, changes as much next to it. The log ratio,
   averaged along the boundary over WINDOW rows, must reach SHARP: the average rides over
   dark stretches where a multiply leaves black black and the step vanishes;
2. runs of such rows (>= MIN_RUN) are checked as a whole: one affine colour map R = M [L, 1]
   must explain the run (its residual at most FIT of what "no change" leaves). This is the
   two-sided colour test. Where the near side holds several colours (VARIETY) the map
   proves the edge; along a flat stretch (a block edge across plain background, or a wall
   next to the sky) any map fits, so such a run makes only a weak line;
3. runs on (nearly) the same boundary join into one straight line, kept when they cover
   MIN_LINE of the picture's side. A line is then drawn on both ways until the picture
   contradicts it: a mid-tone pixel with no step across (multiply, screen and overlay leave
   only black and white as they were). Its ends snap
   to the perpendicular lines they reach: blocks are rectangles, so an edge lost in the dark
   is drawn on. A weak line stays only where it meets a proven one (the plain-background
   side of a block whose other sides cross the picture).

Two parallel lines whose free ends line up imply the block side that joins them (an edge
through plain background is often not seen; three sides of a rectangle cut nothing out).
labels() cuts the picture along the lines into regions (a dangling line cuts nothing).
Searching 1/2- and 1/4-size copies too (for edges whose step is no bigger than the drawing's
own detail next to them, like sample 2's eye block) found 79 -> 83% of eva edges but put
blocks on 4 -> 9 of 40 clean frames (in-art panels), and still missed the eye block.
The prompt said Hough lines; with blocks known to be axis-aligned, scanning every column and
row is that transform restricted to 0 / 90 degrees, and lets each row be tested on both sides.
"""

import numpy as np
from scipy import ndimage

from unfilter.report import Detection

GAP = 1  # px skipped each side of the boundary
ALONG = 7  # px averaged along the boundary before comparing the sides (grain / 7 in variance)
AWAY = 4  # px: the "same distance, not across the boundary" comparison
NOISE = 0.004  # floor of step and side (grain + JPEG between two pixels, 3 channels summed)
WINDOW = 32  # rows the sharpness (and a contradiction) is averaged over
SHARP = 0.8  # mean log(step / side) along the boundary
MIN_RUN = 48  # rows
MAX_HOLE = 8  # rows inside a run that may fail
FIT = 0.35  # whole-run residual of the colour map / residual of "no change"
VARIETY = 0.01  # colour variance along the near side of a run (3 channels summed)
SNAP = 3  # px: runs this close are one line
MIN_LINE = 0.2  # of the picture's side covered by a line's runs
MID_TONE = (0.12, 0.88)  # luma of a pixel every blend mode changes (only black and white stay,
#   and gray under a plain gray block; eva and sample 2 lighten theirs)
STILL = 0.002  # |R - L|^2 below this (averaged along): no step (3 channels summed)
CONTRADICT = 0.5  # share of rows (over WINDOW) with a mid-tone pixel and no step
SNAP_END = 16  # px: a line's end joins a perpendicular line (or the border) this close
MIN_SIDE = 64  # px: smaller pictures are not searched
MIN_STEP = 0.02  # median step along a proven line: edits recolour hard (in-art glows, HUD tints
#   and soft panel borders passed the colour test with steps around 0.017)
MAX_LINES = 12  # proven lines in an edit (eva: 2-9); a frame full of straight HUD lines is art
SAME = 6  # px: parallel overlapping lines this close are one edge (screen / gray blocks put a
#   second line 4-5 px inside), the stronger kept
THIN = 20  # px: further apart but within this, and the picture alike just outside both, the
#   two sides of a stripe (a neon tube, a pole, a HUD bar), not of a block (a hair outline
#   18 px from a block edge is no stripe: the two outsides differ)
ALIKE = 0.25  # outside-to-outside change / change across the first line, for a stripe
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _smooth(values: np.ndarray, size: int) -> np.ndarray:
    return ndimage.uniform_filter1d(values, size, axis=0, mode="nearest")


def _across(picture: np.ndarray, x, far: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Columns just left and right of boundary x (between x-1 and x), `far` px further out."""
    left = picture[:, np.asarray(x) - 1 - GAP - far].astype(np.float32)
    right = picture[:, np.asarray(x) + GAP + far].astype(np.float32)
    return left, right


def _runs(ok: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) of the runs of True at least MIN_RUN long, holes <= MAX_HOLE bridged."""
    out, start, last = [], None, None
    for row in np.flatnonzero(ok):
        if start is not None and row - last <= MAX_HOLE + 1:
            last = row
            continue
        if start is not None and last + 1 - start >= MIN_RUN:
            out.append((int(start), int(last + 1)))
        start = last = row
    if start is not None and last + 1 - start >= MIN_RUN:
        out.append((int(start), int(last + 1)))
    return out


def colour_map(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, float]:
    """(M, fit): the affine colour map right ~ [left, 1] @ M (4 x 3) by least squares, and its
    residual over the residual of "no change" (0: explains the step fully, 1: not at all)."""
    p = np.concatenate([left, np.ones((len(left), 1))], axis=1).astype(np.float64)
    m, *_ = np.linalg.lstsq(p, right.astype(np.float64), rcond=None)
    residual = float(((right - p @ m) ** 2).sum())
    change = float(((right - left) ** 2).sum())
    return m, residual / max(change, 1e-9)


def _along(picture: np.ndarray) -> np.ndarray:
    """The picture averaged over ALONG px down each column (along vertical boundaries)."""
    return ndimage.uniform_filter1d(picture.astype(np.float32), ALONG, axis=0, mode="nearest")


def _segments(picture: np.ndarray, axis: str) -> list[dict]:
    """Runs along boundaries that pass both tests (vertical boundaries of `picture`, already
    averaged along them)."""
    xs = np.arange(GAP + 1 + AWAY, picture.shape[1] - GAP - AWAY)
    left, right = _across(picture, xs)
    left_far, right_far = _across(picture, xs, AWAY)
    step = ((right - left) ** 2).sum(-1)
    side = np.maximum(((left - left_far) ** 2).sum(-1), ((right - right_far) ** 2).sum(-1))
    sharpness = np.clip(np.log((step + NOISE) / (side + NOISE)), -2, 3)
    sharp = _smooth(sharpness, WINDOW) > SHARP
    found = []
    for k in np.flatnonzero(sharp.any(axis=0)):
        for start, stop in _runs(sharp[:, k]):
            # either side may be the block: untouched -> block is a function (a colour
            # block keeps only the luma of what was under it), block -> untouched need not be
            sides = (left[start:stop, k], right[start:stop, k])
            fit, source = min((colour_map(a, b)[1], a) for a, b in (sides, sides[::-1]))
            if fit <= FIT:
                strength = float(np.median(step[start:stop, k]))
                weak = float(np.trace(np.cov(source.T))) < VARIETY
                found.append(
                    {"axis": axis, "pos": int(xs[k]), "start": start, "stop": stop}
                    | {"strength": strength, "fit": fit, "weak": weak}
                )
    # strongest first: one edge passes at the boundaries next to it too, and _lines() puts
    # the line where its strongest run is (dropping the weaker neighbours here lost coverage)
    return sorted(found, key=lambda s: -s["strength"])


def _contradicted(picture: np.ndarray, pos: int) -> np.ndarray:
    """Per row along boundary `pos`: smoothed share of rows whose near pixel any block would
    have changed (mid-tone) with no step across."""
    left, right = _across(picture, pos)
    luma = left @ LUMA
    mid = (luma > MID_TONE[0]) & (luma < MID_TONE[1])
    still = ((right - left) ** 2).sum(-1) < STILL
    return _smooth((mid & still).astype(np.float32), WINDOW)


def _lines(picture: np.ndarray, segments: list[dict], axis: str) -> list[dict]:
    """Segments on one boundary -> lines, drawn on until the picture contradicts them."""
    length = picture.shape[0]
    groups: list[list[dict]] = []
    for s in segments:  # strongest first: a group sits where its strongest run is
        for group in groups:
            if abs(group[0]["pos"] - s["pos"]) <= SNAP:
                group.append(s)
                break
        else:
            groups.append([s])
    lines = []
    for group in groups:
        covered = np.zeros(length, dtype=bool)
        for s in group:
            covered[s["start"] : s["stop"]] = True
        if covered.sum() < MIN_LINE * length:
            continue
        pos = group[0]["pos"]
        rate = _contradicted(picture, pos)
        start = min(s["start"] for s in group)
        stop = max(s["stop"] for s in group)
        while start > 0 and rate[start - 1] < CONTRADICT:
            start -= 1
        while stop < length and rate[stop] < CONTRADICT:
            stop += 1
        lengths = [s["stop"] - s["start"] for s in group]
        fit = float(np.average([s["fit"] for s in group], weights=lengths))
        step = float(np.average([s["strength"] for s in group], weights=lengths))
        weak = all(s["weak"] for s in group) or step < MIN_STEP
        lines.append(
            {"axis": axis, "pos": pos, "start": start, "stop": stop}
            | {"covered": int(covered.sum()), "fit": round(fit, 3), "step": round(step, 4)}
            | {"weak": weak}
        )
    return lines


def _snap(lines: list[dict], height: int, width: int) -> None:
    """Each line end moves onto the perpendicular line (or the border) within SNAP_END."""
    for _ in range(2):  # twice: a corner settles after both of its lines moved
        for line in lines:
            length = height if line["axis"] == "v" else width
            crossing = [
                p["pos"]
                for p in lines
                if p["axis"] != line["axis"]
                and p["start"] - SNAP_END <= line["pos"] <= p["stop"] + SNAP_END
            ]
            for end in ("start", "stop"):
                targets = [0, length, *crossing]
                nearest = min(targets, key=lambda t: abs(t - line[end]))
                if abs(nearest - line[end]) <= SNAP_END:
                    line[end] = int(nearest)


def _free(end: int, line: dict, lines: list[dict], length: int) -> bool:
    """True when this end of the line lies on no perpendicular line and not on the border."""
    if end in (0, length):
        return False
    return not any(
        p["axis"] != line["axis"] and p["pos"] == end and p["start"] <= line["pos"] <= p["stop"]
        for p in lines
    )


def _across_step(img: np.ndarray, axis: str, lo: int, hi: int, near: int) -> int:
    """The boundary within 2 x SNAP_END of `near` (an `axis` line from lo to hi) with the
    biggest colour step, averaged along all of it: the ends of lines drawn on overshoot by up
    to half a WINDOW (10 px under a block put 10 untouched rows into it)."""
    picture = img if axis == "v" else img.transpose(1, 0, 2)
    rows = slice(lo + SNAP, max(hi - SNAP, lo + SNAP + 1))
    best, best_step = near, -1.0
    for pos in range(
        max(near - 2 * SNAP_END, GAP + 1), min(near + 2 * SNAP_END, picture.shape[1] - GAP)
    ):
        left, right = _across(picture[rows], pos)
        step = float(((right - left) ** 2).sum(-1).mean())
        if step > best_step:
            best, best_step = pos, step
    return best


def _close(img: np.ndarray, lines: list[dict]) -> list[dict]:
    """The block sides implied by pairs of parallel lines whose free ends line up (within
    SNAP_END): a weak line joining those ends, where the step across is biggest."""
    height, width = img.shape[:2]
    implied = []
    for i, a in enumerate(lines):
        length = height if a["axis"] == "v" else width
        for b in lines[i + 1 :]:
            if b["axis"] != a["axis"] or abs(a["pos"] - b["pos"]) < MIN_RUN:
                continue
            for end in ("start", "stop"):
                ends = (a[end], b[end])
                if abs(ends[0] - ends[1]) > SNAP_END:
                    continue
                if not all(_free(e, ln, lines, length) for e, ln in zip(ends, (a, b), strict=True)):
                    continue
                lo, hi = sorted((a["pos"], b["pos"]))
                axis = "h" if a["axis"] == "v" else "v"
                pos = _across_step(img, axis, lo, hi, int(round(sum(ends) / 2)))
                implied.append(
                    {"axis": axis, "pos": pos, "start": lo, "stop": hi}
                    | {"covered": 0, "fit": FIT, "step": 0.0, "weak": True, "implied": True}
                )
                a[end] = b[end] = pos
    return implied


def _meets(line: dict, others: list[dict]) -> bool:
    """True when one of the line's ends lies on a perpendicular line of `others`."""
    return any(
        p["axis"] != line["axis"]
        and p["start"] <= line["pos"] <= p["stop"]
        and p["pos"] in (line["start"], line["stop"])
        for p in others
    )


def labels(shape: tuple[int, ...], lines: list[dict]) -> np.ndarray:
    """(H, W) region id of every pixel (0..n-1, in raster order): the picture cut along the
    lines. The cut coordinates split it into rectangular cells; neighbouring cells join unless
    a line covers the edge between them."""
    height, width = shape[:2]
    vertical = [ln for ln in lines if ln["axis"] == "v" and 0 < ln["pos"] < width]
    horizontal = [ln for ln in lines if ln["axis"] == "h" and 0 < ln["pos"] < height]
    xs = sorted(
        {0, width, *(ln["pos"] for ln in vertical)}
        | {min(max(e, 0), width) for ln in horizontal for e in (ln["start"], ln["stop"])}
    )
    ys = sorted(
        {0, height, *(ln["pos"] for ln in horizontal)}
        | {min(max(e, 0), height) for ln in vertical for e in (ln["start"], ln["stop"])}
    )
    nx, ny = len(xs) - 1, len(ys) - 1
    parent = list(range(nx * ny))

    def root(cell: int) -> int:
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    def cut(lines_on: list[dict], pos: int, lo: int, hi: int) -> bool:
        return any(ln["pos"] == pos and ln["start"] <= lo and ln["stop"] >= hi for ln in lines_on)

    for j in range(ny):
        for i in range(nx):
            here = j * nx + i
            if i + 1 < nx and not cut(vertical, xs[i + 1], ys[j], ys[j + 1]):
                parent[root(here)] = root(here + 1)
            if j + 1 < ny and not cut(horizontal, ys[j + 1], xs[i], xs[i + 1]):
                parent[root(here)] = root(here + nx)
    ids: dict[int, int] = {}
    cell_region = np.array([ids.setdefault(root(c), len(ids)) for c in range(nx * ny)])
    cell_x = np.searchsorted(xs, np.arange(width), side="right") - 1
    cell_y = np.searchsorted(ys, np.arange(height), side="right") - 1
    return cell_region.reshape(ny, nx)[cell_y[:, None], cell_x[None, :]].astype(np.int32)


def _overlap(a: dict, b: dict) -> bool:
    """Parallel and running alongside each other for over half of the shorter one."""
    shared = min(a["stop"], b["stop"]) - max(a["start"], b["start"])
    shorter = min(a["stop"] - a["start"], b["stop"] - b["start"])
    return a["axis"] == b["axis"] and shared > shorter / 2


def _stripe(img: np.ndarray, a: dict, b: dict) -> bool:
    """True when parallel lines a and b are the two sides of a thin bar: the picture just
    outside both is alike, unlike the bar between them."""
    picture = img if a["axis"] == "v" else img.transpose(1, 0, 2)
    first, second = sorted((a["pos"], b["pos"]))
    rows = slice(max(a["start"], b["start"]), min(a["stop"], b["stop"]))
    outside_1, inside = _across(picture[rows], first)
    _, outside_2 = _across(picture[rows], second)
    across = float(((inside - outside_1) ** 2).sum(-1).mean())
    outsides = float(((outside_2 - outside_1) ** 2).sum(-1).mean())
    return outsides < ALIKE * across


def _stripes(img: np.ndarray, lines: list[dict]) -> list[dict]:
    """One line per edge, and none for the two sides of a thin stripe."""
    kept: list[dict] = []
    for line in sorted(lines, key=lambda ln: -ln["step"] * ln["covered"]):
        if not any(_overlap(line, k) and abs(line["pos"] - k["pos"]) <= SAME for k in kept):
            kept.append(line)
    thin = {
        i
        for i, a in enumerate(kept)
        for j, b in enumerate(kept)
        if i != j
        and _overlap(a, b)
        and SAME < abs(a["pos"] - b["pos"]) <= THIN
        and _stripe(img, a, b)
    }
    return [line for k, line in enumerate(kept) if k not in thin]


def _corners(lines: list[dict]) -> int:
    """Pairs of lines that meet or cross: a block's corner. Every edit has one; a lone
    straight line across the picture (a horizon, a neon stripe) is no block."""
    return sum(
        a["axis"] != b["axis"]
        and b["start"] <= a["pos"] <= b["stop"]
        and a["start"] <= b["pos"] <= a["stop"]
        for i, a in enumerate(lines)
        for b in lines[i + 1 :]
    )


def _confidence(line: dict) -> float:
    """Covered 3 x MIN_RUN rows with a fit of half of FIT or better: 1."""
    length = np.clip(line["covered"] / (3 * MIN_RUN), 0, 1)
    fit = np.clip((FIT - line["fit"]) / (FIT / 2), 0, 1)
    return float(length * fit)


def detect(img: np.ndarray) -> Detection | None:
    """A "color_blocks" Detection: {"lines": [...], "regions": [{id, bbox, area}]}, or None."""
    height, width = img.shape[:2]
    if min(height, width) < MIN_SIDE:
        return None
    lines = []
    for axis, picture in (("v", img), ("h", img.transpose(1, 0, 2))):
        picture = _along(picture)
        lines += _lines(picture, _segments(picture, axis), axis)
    lines = _stripes(img, lines)
    _snap(lines, height, width)
    proven = [line for line in lines if not line["weak"]]
    if not proven:
        return None
    lines = proven + [line for line in lines if line["weak"] and _meets(line, proven)]
    _snap(lines, height, width)
    lines += _close(img, lines)
    cut = labels(img.shape, lines)
    if cut.max() == 0:
        return None
    found = []
    for k in range(int(cut.max()) + 1):
        ys, xs = np.nonzero(cut == k)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        found.append({"id": k, "bbox": bbox, "area": int(len(xs))})
    for line in lines:
        line["confidence"] = round(_confidence(line), 3)
    confidence = max(line["confidence"] for line in proven)
    if not _corners(lines) or len(proven) > MAX_LINES:
        confidence = min(confidence, 0.3)  # reported, not acted on
    return Detection("color_blocks", {"lines": lines, "regions": found}, confidence)
