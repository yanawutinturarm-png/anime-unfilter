"""Generative fill: repaint only what no inverse could bring back (report.lost_info_mask),
through the owner's ComfyUI workflow (comfy_client), and record that it is AI-generated.

It runs only when the owner gives a workflow and the lost area covers more than MIN_SHARE of
the picture, or the owner marked what to repaint (a "marked" detection: restore --mask, e.g.
text over the picture; then any size goes). The holes (connected lost areas), cut into pieces
if the workflow asks for it (_pieces), go to the workflow one crop at a time, the largest hole
first: the piece's box plus PAD px of context on each side (a model repaints a hole better when
it sees what is around it), grown to the size the workflow's model works at
(comfy_client.working_size: LaMa 256, SD1.5 512). One box around text spread over the picture
would be shrunk to that size and come back blurred. Every lost pixel still unpainted in the crop
is made transparent, so the model never sees bad pixels, but only the pieces lying wholly in the
crop (rim included) are pasted from it: a piece cut by the crop's edge would be filled from half
its surroundings, so it gets its own turn, with the pieces painted before it as context.

The crop is scaled so its longer side is that size, both sides a multiple of 16, and the result
is scaled back. A model then works at its own size: SD1.5 drew things that are not there on
sample 3's 256 px crops, half its size. And a latent model crops any other size to a multiple of
8 and returns less (417 x 543 came back 416 x 536), which stretched back would sit shifted.

The result is pasted back only inside the holes plus a FEATHER px rim, faded out by distance,
so every other pixel stays exactly as the inverses left it (CLAUDE.md: generative stages touch
only the mask plus feathering).

Where only colour was lost (a "chroma_lost" detection: gray blocks, near-opaque colour layers)
the line art and brightness are still there, so only the result's colour is taken (CIELAB: L
from the picture, a and b from the workflow), and in the rim around such a spot too (each rim
pixel follows its nearest lost pixel). A plain inpainting workflow drew a new face over sample
2's gray block; this way any workflow only colours it.

Never over an artist's credit: the pixels of any signature / watermark / credit detection are
taken out of the mask first, and the report warns (CLAUDE.md ethics).

The prompt: the owner's, else the text typed in the workflow's prompt node, else PROMPT. A graph may
need its own: Qwen only sees a flat colour where the hole is, so its prompt has to name that colour.

Stage: (img, report, fill) -> (img, report). Without a workflow it does nothing.
"""

import math
from dataclasses import dataclass, field
from itertools import pairwise

import cv2
import numpy as np
from scipy import ndimage
from skimage.color import lab2rgb, rgb2lab

from unfilter.generative.comfy_client import (
    ComfyClient,
    ComfyError,
    cuts_holes,
    own_prompt,
    working_size,
)
from unfilter.report import Detection, FilterReport

MIN_SHARE = 0.005  # a smaller lost area is not worth a generative pass (Phase 4.1 prompt)
PAD = 48  # px of context around a hole's box
MULTIPLE = 16  # px: sides sent are a multiple of this (latents are 1/8, FLUX / Qwen patch 2x2)
FEATHER = 6  # px over which a repainted pixel fades into its untouched neighbours
CREDITS = ("signature", "watermark", "credit")  # detection types never repainted
PROMPT = (
    "Restore the masked area of this anime frame. Keep the exact line art and pose. Clean cel "
    "shading, no text, no glitch, no halftone, no scanlines, natural anime colors."
)


@dataclass(frozen=True)
class FillOptions:
    workflow: dict  # API format, with the titles comfy_client knows
    name: str = "workflow"  # for the report and the PNG
    prompt: str | None = None  # None: the text in the workflow's prompt node, or PROMPT
    seed: int = 0
    client: ComfyClient = field(default_factory=ComfyClient)


def _box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the mask's True pixels."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def _pieces(lost: np.ndarray, size: int, cut: bool) -> tuple[np.ndarray, int]:
    """Labels of the pieces to paint one crop at a time, numbered in painting order (the largest
    hole first), and how many there are. Without cut, each hole is one piece.

    A long hole in one crop is shrunk with it: with LaMa a 1100 x 64 subtitle bar came back a
    smear (20.4 dB on clean frames; cut, 23.1 dB). Only for a workflow whose model fills from the
    surroundings: a model that draws draws each piece on its own, and SD1.5 made a caption bar
    with gibberish of that same bar (6.3 dB; 10.5 dB in one crop) and two halves of a face.

    The cut depends on the hole's thickness: twice the distance from its middle to a real pixel.
    A thin hole, which fits a crop across, is cut in both directions until every piece fits at
    1:1, because real pixels stay close to every piece. A thicker one is cut into pieces about
    as long as it is thick, so a solid block stays whole: a piece inside a cut block has nothing
    real around it, and a grid made a gray smear (-1.4 dB)."""
    fits = max(size - 2 * PAD, size // 2)  # this long plus PAD on each side is not shrunk
    holes, count = ndimage.label(lost, structure=np.ones((3, 3), dtype=bool))
    numbers = np.arange(1, count + 1)
    thickness = 2 * ndimage.maximum(ndimage.distance_transform_edt(lost), holes, numbers)
    areas = np.bincount(holes.ravel(), minlength=count + 1)
    boxes = ndimage.find_objects(holes)
    pieces = np.zeros_like(holes)
    piece = 0
    for hole in sorted(numbers, key=lambda k: -areas[k]):
        thick = thickness[hole - 1]
        cuts = []
        for span in boxes[hole - 1]:
            length = span.stop - span.start
            parts = math.ceil(length / fits) if thick <= fits else max(round(length / thick), 1)
            parts = parts if cut else 1
            cuts.append(np.linspace(span.start, span.stop, parts + 1).round().astype(int))
        for top, bottom in pairwise(cuts[0]):
            for left, right in pairwise(cuts[1]):
                mine = holes[top:bottom, left:right] == hole
                if mine.any():
                    piece += 1
                    pieces[top:bottom, left:right][mine] = piece
    return pieces, piece


def _span(start: int, stop: int, total: int, size: int) -> tuple[int, int]:
    """A crop's extent along one axis: [start, stop) plus PAD on each side, grown to size, slid
    back inside [0, total) so it keeps its length where the picture allows."""
    start, stop = start - PAD, stop + PAD
    grow = max(size - (stop - start), 0)
    start, stop = start - grow // 2, stop + grow - grow // 2
    shift = max(-start, 0) - max(stop - total, 0)
    return max(start + shift, 0), min(stop + shift, total)


def _scaled(crop: np.ndarray, hidden: np.ndarray, size: int):
    """The crop and its mask with the longer side at size px and both sides a multiple of
    MULTIPLE. A scaled pixel that touches a hidden one is hidden, plus 2 px more, so the bicubic
    scaling back reads only painted pixels inside a hole."""
    height, width = hidden.shape
    scale = size / max(height, width)
    shape = [max(round(n * scale / MULTIPLE), 1) * MULTIPLE for n in (width, height)]
    if shape == [width, height]:
        return crop, hidden
    shrink = scale < 1
    picture = cv2.resize(crop, shape, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
    mask = hidden.astype(np.float32)
    mask = cv2.resize(mask, shape, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    mask = ndimage.binary_dilation(mask > 0, np.ones((3, 3), dtype=bool), iterations=2)
    return np.clip(picture, 0, 1), mask


def _back(painted: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The workflow's result at the crop's (height, width) again."""
    if painted.shape[:2] == shape:
        return painted
    shrink = painted.shape[0] * painted.shape[1] > shape[0] * shape[1]
    method = cv2.INTER_AREA if shrink else cv2.INTER_CUBIC
    return np.clip(cv2.resize(painted, (shape[1], shape[0]), interpolation=method), 0, 1)


def _inside(box: tuple[slice, slice], crop: tuple[int, int, int, int], shape) -> bool:
    """Whether a hole and its feathered rim lie in the crop (top, bottom, left, right); the
    picture's edge cuts a rim anyway."""
    (rows, cols), (top, bottom, left, right), (height, width) = box, crop, shape
    return (
        max(rows.start - FEATHER, 0) >= top
        and min(rows.stop + FEATHER, height) <= bottom
        and max(cols.start - FEATHER, 0) >= left
        and min(cols.stop + FEATHER, width) <= right
    )


def _feathered(mask: np.ndarray) -> np.ndarray:
    """1 inside the mask, falling linearly to 0 at FEATHER px outside it, 0 beyond."""
    distance = ndimage.distance_transform_edt(~mask)
    return np.clip(1.0 - distance / (FEATHER + 1), 0.0, 1.0).astype(np.float32)


def _colour_only(crop: np.ndarray, painted: np.ndarray, hole: np.ndarray, only: np.ndarray):
    """painted, but where the nearest lost pixel lost only its colour: crop's lightness with
    painted's colour."""
    _, (rows, cols) = ndimage.distance_transform_edt(~hole, return_indices=True)
    here = only[rows, cols]
    lab = rgb2lab(painted)
    lab[..., 0] = rgb2lab(crop)[..., 0]
    recoloured = np.clip(lab2rgb(lab), 0, 1).astype(np.float32)
    return np.where(here[..., None], recoloured, painted)


def apply(
    img: np.ndarray, report: FilterReport, fill: FillOptions | None = None
) -> tuple[np.ndarray, FilterReport]:
    if fill is None:
        return img, report
    lost = report.lost_info_mask.copy()
    guarded = np.zeros_like(lost)  # credits: neither repainted nor faded into
    for credit in (d for d in report.detections if d.type in CREDITS):
        mine = np.ones_like(lost) if credit.mask is None else credit.mask
        guarded |= mine
        if (lost & mine).any():
            lost &= ~mine
            report = report.with_note(
                f"fill: a {credit.type} lies in the lost area; it is not repainted (an artist's "
                "credit is never removed or redrawn)"
            )
    share = float(lost.mean())
    if not lost.any() or (share <= MIN_SHARE and report.find("marked") is None):
        note = f"fill: lost area {share:.2%} of the picture, not over {MIN_SHARE:.1%}"
        return img, report.with_note(note + ": nothing repainted")
    colourless = report.find("chroma_lost")
    chroma = np.zeros_like(lost)
    if colourless is not None and colourless.mask is not None:
        chroma = colourless.mask
    size = working_size(fill.workflow)
    prompt = fill.prompt or own_prompt(fill.workflow) or PROMPT
    labels, count = _pieces(lost, size, cuts_holes(fill.workflow))
    boxes = ndimage.find_objects(labels)
    todo = list(range(1, count + 1))
    out, remaining, touched = img.copy(), lost.copy(), np.zeros_like(lost)
    regions, recoloured = [], 0
    while todo:
        rows, cols = boxes[todo[0] - 1]
        top, bottom = _span(rows.start, rows.stop, lost.shape[0], size)
        left, right = _span(cols.start, cols.stop, lost.shape[1], size)
        crop_box = (top, bottom, left, right)
        whole = {k for k in todo if _inside(boxes[k - 1], crop_box, lost.shape)}
        hole = np.isin(labels[top:bottom, left:right], list(whole))
        crop, fade = out[top:bottom, left:right], _feathered(hole)
        # The rim over what is already painted is hidden too, and painted anew: a model like LaMa
        # returns what it is shown as it is, and the seam would stay a hard line (sample 3).
        rim = lost[top:bottom, left:right] & (fade > 0)
        hidden = remaining[top:bottom, left:right] | rim
        picture, shown = _scaled(crop, hidden, size)
        try:
            painted = fill.client.run(fill.workflow, picture, shown, prompt, fill.seed)
        except ComfyError as exc:
            if not regions:
                return img, report.with_note(f"fill: nothing repainted: {exc}")
            report = report.with_note(
                f"fill: stopped after {len(regions)} crops, the rest is not repainted: {exc}"
            )
            break
        painted = _back(painted, crop.shape[:2])  # also if the workflow resized it itself
        only = chroma[top:bottom, left:right] & hole
        if only.any():
            painted = _colour_only(crop, painted, hole, only)
            recoloured += int(only.sum())
        weight = (fade * ~guarded[top:bottom, left:right])[..., None]
        out[top:bottom, left:right] = crop * (1 - weight) + painted * weight
        touched[top:bottom, left:right] |= weight[..., 0] > 0
        remaining[top:bottom, left:right] &= ~hole
        x0, y0, x1, y1 = _box(hole)
        regions.append([left + x0, top + y0, left + x1, top + y1])
        todo = [k for k in todo if k not in whole]
    painted_share = float((lost & ~remaining).mean())
    if recoloured:
        report = report.with_note(
            f"fill: {recoloured / (lost & ~remaining).sum():.0%} of the repainted area had lost "
            "only colour: its drawing and brightness are kept, only colour comes from the workflow"
        )
    params = {"regions": regions, "workflow": fill.name, "size": size, "seed": fill.seed}
    params["prompt"] = prompt
    report = report.with_detection(Detection("ai_generated", params, 1.0, mask=touched))
    note = (
        f"fill: {painted_share:.1%} of the picture repainted by ComfyUI ({fill.name}, {size} px, "
        f"seed {fill.seed}, {len(regions)} crops): AI-generated, not recovered"
    )
    return np.clip(out, 0, 1).astype(np.float32), report.with_note(note).with_stage("fill")
