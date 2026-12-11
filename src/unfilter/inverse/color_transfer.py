"""Colour for regions whose colour is gone (after blend_invert).

A gray block keeps the brightness of what was under it but not its colour, and no inverse
brings that back. In order:

- a reference picture (the same scene from another frame, or the official art, given by the
  owner with --reference) in which the picture can be found (match.line_up: the source frame of
  a crop, a neighbouring frame of the shot): each lost pixel takes the CIELAB a* / b* of its own
  spot in the lined-up reference. On sample 2 the frame-wide colour of each brightness put the
  cyan seat's and the window's colours on the face (19.6 -> 21.1 dE); its source frame lines up
  at 0.74;
- otherwise, with or without a reference, no spot of anything says what a lost pixel was, so
  colour comes from the pixels around the hole that still have theirs (_spread), and it stops at
  lines: neighbours of like lightness get like colour (Levin, Lischinski, Weiss 2004,
  "Colorization using optimization"). A black line, or a shadow's edge, nearly cuts two regions
  apart, so each region that crosses the hole's rim carries its own colour in. A reference that
  does not line up is not used: taking each pixel's colour from what pixels of its brightness
  have there was on average worse than leaving the block gray, and it left a coloured rectangle
  (numbers below). Its limits: a region that does not reach the rim takes what creeps through
  its lines (CUT), so an eye inside a block can come out wrong. And nothing says a neighbour's
  colour is true: an edited neighbour lends its wrong colour (a lavender face next to a beige
  block comes out beige). `--untouched` undoes more of them first;
- if no pixel of the picture has its colour (all of it gray) and there is a reference, each lost
  pixel takes the colour that pixels of the same brightness have in the reference: the
  reference's pixels are sorted by CIELAB L* into BINS, each bin's mean a* and b* is "the colour
  of that brightness" there, and every lost pixel reads it at its own L* (interpolated between
  bins). Then the region's a* / b* spread is matched to the reference's (mean and std, Reinhard
  et al. 2001), so a face does not come out flatter than in the reference. With no reference it
  stays gray.

Only pixels of the "chroma_lost" detection change; their L* stays as it was restored, and they
stay in lost_info_mask: the colour is a guess, not a recovery. A strip of the block that the mask
missed stays gray.

Colour alone (CIEDE2000 with the truth's L*), the block left gray / the reference's colour of
brightness / now: 3 clean frames with a block cut in 22.6 / 4.3 / 1.3; sample 2 with another shot of
the same man 15.5 / 18.1 / 12.2; 71 eva_blocks crops that played no part in choosing the settings,
whose neighbours are edited too, 15.7 / 16.2 / 12.2 (by more than 0.5, better than gray on 47 and
worse on 22). See docs/decisions.md, ADR-005.

Stage: (img, report, reference=None, spread=True) -> (img, report). spread=False leaves what only
_spread could colour gray, for a --fill workflow: a colouring graph must see what is gray.
"""

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu
from skimage.color import lab2rgb, rgb2lab

from unfilter.match import line_up
from unfilter.report import FilterReport

BINS = 32  # L* bins of the reference
MIN_COUNT = 20  # reference pixels a bin needs to count
SAMPLE = 200_000  # reference pixels used at most
LINE_SIGMA = 1.5  # L*: a jump of this much leaves two neighbours 0.6 of their link, 3 times this
#   leaves 0.01. No value won on all of 3 bench frames, 53 eva_blocks crops and sample 2: 1 gave
#   1.21, 11.21, 12.59; 1.5 gave 1.29, 11.57, 12.21; 2 gave 1.36, 11.91, 12.22
RIM_GAP = 4  # px around the hole not read as its rim: block edges are found to about a pixel, and
#   JPEG smears colour across them, so the pixels next to the hole can be the block's own gray. With
#   true neighbours, JPEG q75, a mask 1 px off: gap 0 gave 7.21, 1 2.54, 2 1.72, 4 1.43, 6 1.65
CUT = 1e-4  # the link left across the strongest line, so a closed region still gets a colour.
#   More runs colours together, which true rims punish and the eva crops' wrong ones reward (less
#   of a wrong colour). 1e-2: 2.00, 10.03, 12.94; 1e-3: 1.44, 10.86, 12.23; 1e-4: 1.29, 11.57, 12.21


def _colour_of_brightness(reference_lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(bin centres in L*, (n, 2) mean a*, b* of each bin) over the reference's bins."""
    pixels = reference_lab.reshape(-1, 3)
    if len(pixels) > SAMPLE:
        pixels = pixels[np.linspace(0, len(pixels) - 1, SAMPLE).astype(int)]
    edges = np.linspace(0, 100, BINS + 1)
    which = np.clip(np.digitize(pixels[:, 0], edges) - 1, 0, BINS - 1)
    counts = np.bincount(which, minlength=BINS)
    sums = np.stack([np.bincount(which, pixels[:, k], minlength=BINS) for k in (1, 2)], -1)
    used = counts >= MIN_COUNT
    centres = (edges[:-1] + edges[1:]) / 2
    return centres[used], sums[used] / counts[used, None]


def _spread(
    values: np.ndarray, hole: np.ndarray, unknown: np.ndarray, lightness: np.ndarray
) -> np.ndarray:
    """values (H, W, C) with the unknown pixels (the hole and the gap around it) filled in from the
    known ones: each becomes the mean of its 4 neighbours, weighted by exp(-jump in lightness ^ 2
    / (2 LINE_SIGMA ^ 2)) + CUT. A link across the hole's edge always gets the full weight: the
    same drawing runs on across a block's edge, and a lightened block, as on sample 2 and in
    eva_blocks, jumps all along it. Read as a line, that jump let colour in only as weakly as across
    real lines, and regions ran together.

    All those means at once are one sparse system of linear equations in the unknown pixels,
    with the known neighbours on the right-hand side. It is solved directly, once for all
    channels: a 156,000 px hole took about 1 s, 1.3 M px about 21 s. At least one pixel must be
    known, or the system has no single answer."""
    rows, cols = np.nonzero(unknown)
    index = np.full(unknown.shape, -1, dtype=np.int64)
    index[rows, cols] = np.arange(len(rows))
    diagonal = np.zeros(len(rows))
    right = np.zeros((len(rows), values.shape[2]))
    links_from, links_to, links = [], [], []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        y, x = rows + dy, cols + dx
        here = np.flatnonzero((y >= 0) & (y < unknown.shape[0]) & (x >= 0) & (x < unknown.shape[1]))
        y, x = y[here], x[here]
        jump = lightness[rows[here], cols[here]] - lightness[y, x]
        across = hole[rows[here], cols[here]] != hole[y, x]
        weight = np.where(across, 1.0, np.exp(-(jump**2) / (2 * LINE_SIGMA**2))) + CUT
        diagonal[here] += weight
        other = unknown[y, x]
        links_from.append(here[other])
        links_to.append(index[y[other], x[other]])
        links.append(-weight[other])
        right[here[~other]] += weight[~other, None] * values[y[~other], x[~other]]
    links_from.append(np.arange(len(rows)))
    links_to.append(np.arange(len(rows)))
    links.append(diagonal)
    system = sparse.csc_matrix(
        (np.concatenate(links), (np.concatenate(links_from), np.concatenate(links_to))),
        shape=(len(rows), len(rows)),
    )
    filled = values.astype(np.float64)
    filled[rows, cols] = splu(system).solve(right)
    return filled


def apply(
    img: np.ndarray,
    report: FilterReport,
    reference: np.ndarray | None = None,
    spread: bool = True,
) -> tuple[np.ndarray, FilterReport]:
    gone = report.find("chroma_lost")
    if gone is None or gone.mask is None or not gone.mask.any():
        return img, report
    mask = gone.mask
    if reference is not None:
        aligned, score = line_up(reference.astype(np.float32), img.astype(np.float32))
        if aligned is not None:
            lab = rgb2lab(img)
            lab[mask, 1:] = rgb2lab(aligned)[mask, 1:]
            out = img.copy()
            out[mask] = np.clip(lab2rgb(lab[mask][None])[0], 0, 1)
            note = (
                f"color_transfer: the reference lined up with the picture (match {score:.2f}): "
                f"colour of {mask.sum()} px taken from the same spots (a guess all the same)"
            )
            report = report.with_lost(mask).with_note(note).with_stage("color_transfer")
            return out.astype(np.float32), report
    lab = rgb2lab(img)
    hole = mask | report.lost_info_mask  # other lost pixels hold no colour to spread
    unknown = ndimage.binary_dilation(hole, iterations=RIM_GAP)
    if unknown.all() and reference is not None:
        reference_lab = rgb2lab(reference)
        centres, colours = _colour_of_brightness(reference_lab)
        if len(centres) < 2:
            return img, report.with_note("color_transfer: the reference has too few colours to use")
        lightness = lab[mask][:, 0]
        guessed = np.stack([np.interp(lightness, centres, colours[:, k]) for k in (0, 1)], -1)
        # the guessed colours vary only with brightness: give them the reference's spread
        mean = guessed.mean(axis=0)
        wanted = reference_lab.reshape(-1, 3)[:, 1:].std(axis=0)
        scale = np.minimum(wanted / np.maximum(guessed.std(axis=0), 1e-6), 2.0)
        lab[mask, 1:] = (guessed - mean) * scale + mean
        note = f"color_transfer: colour of {mask.sum()} px taken from the reference (a guess)"
    elif unknown.all():
        note = (
            f"color_transfer: {mask.mean():.0%} of the picture lost its colour; pass "
            "--reference (the same scene, e.g. from trace.moe or the official art) to colour it"
        )
        return img, report.with_note(note)
    elif not spread:
        note = f"color_transfer: {mask.mean():.0%} of the picture lost its colour: left for --fill"
        return img, report.with_note(note)
    else:
        lab[..., 1:] = _spread(lab[..., 1:], hole, unknown, lab[..., 0])
        said = f"colour of {mask.sum()} px spread from the pixels around them, stopping at lines"
        if reference is None:
            note = (
                f"color_transfer: {said} (a guess); pass --reference with a picture that lines "
                "up with this one for its own colours"
            )
        else:
            note = (
                "color_transfer: the reference does not line up with the picture, so it is not "
                f"used: {said} (a guess)"
            )
    out = img.copy()
    out[mask] = np.clip(lab2rgb(lab[mask][None])[0], 0, 1)
    return out.astype(np.float32), report.with_lost(mask).with_note(note).with_stage(
        "color_transfer"
    )
