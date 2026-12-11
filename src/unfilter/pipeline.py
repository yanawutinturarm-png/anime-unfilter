"""Runs pure `(img, FilterReport) -> (img, FilterReport)` stages; saves each to `runs/<ts>/`.

Edits are undone in REVERSE order of how they were made, so the last one (grain, usually)
goes first. Each step detects on the picture as the steps before it left it, then undoes:

    denoise (detect/noise; SCUNet when it can run: inverse/learned_denoise)  ->  align
    (detect/channel_shift)  ->  glitch (detect/glitch_rows)
    ->  notch (detect/fft_peaks; scanlines and screens, AM screens via inverse/descreen)
    ->  blocks (detect/regions + inverse/blend_invert)  ->  color_transfer

First of all, a reference picture that is the very picture the edit was made from (the
source frame found by search: match.same_picture) is the answer itself, lined up to the
edit's framing; nothing is undone or guessed then (CLAUDE.md: reverse search first).

The cyber preset slides bars and then splits the channels, so the split is undone first:
a bar's edges then sit on the same rows in all three channels again. Colour blocks are the
first thing eva_blocks (and sample 2) did, before grain and JPEG, so they are undone last;
color_transfer only paints the blocks whose colour blend_invert found gone.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from unfilter import match
from unfilter.detect import channel_shift, fft_peaks, glitch_rows, noise, regions
from unfilter.generative import fill as repaint
from unfilter.inverse import align, blend_invert, color_transfer, denoise, glitch, notch
from unfilter.io import save_png, save_restored
from unfilter.report import Detection, FilterReport


def _listed(found: Detection | list[Detection] | None) -> list[Detection]:
    if found is None:
        return []
    return list(found) if isinstance(found, list) else [found]


def _nothing(img: np.ndarray) -> None:
    """color_transfer detects nothing itself: it reads blend_invert's "chroma_lost"."""
    return None


# (name, detector on the current picture, stage)
STEPS: tuple[tuple[str, Callable, Callable], ...] = (
    ("denoise", noise.detect, denoise.apply),
    ("align", channel_shift.detect, align.apply),
    ("glitch", glitch_rows.detect, glitch.apply),
    ("notch", fft_peaks.detect, notch.apply),
    ("blocks", regions.detect, blend_invert.apply),
    ("color_transfer", _nothing, color_transfer.apply),
)


def run(
    img: np.ndarray,
    save_dir: str | Path | None = None,
    broad_screens: bool = False,
    reference: np.ndarray | None = None,
    untouched: tuple[int, int] | None = None,
    fill: repaint.FillOptions | None = None,
    marked: np.ndarray | None = None,
) -> tuple[np.ndarray, FilterReport]:
    """Every step in order. With save_dir: 00_input.png, NN_<step>.png after each step,
    lost.png (white = detail gone) and report.json. broad_screens: see inverse/notch;
    reference: a picture of the same scene (undoes blocks and, if it lines up, colours those
    whose colour is gone); untouched: (x, y) of a point the owner knows is untouched (anchors the
    blocks); fill: a ComfyUI workflow that repaints what is still lost, last (generative/fill): a
    gray block then reaches it gray, unless the reference lines up;
    marked: bool (H, W), what the owner marked to repaint (text, a sticker): lost too."""
    folder = None if save_dir is None else Path(save_dir)
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        save_png(img, folder / "00_input.png")
    if reference is not None:
        aligned, score = match.line_up(reference, img)
        if match.same_picture(aligned, img):
            return _found(img, aligned, score, folder)
    options = {notch.apply: {"broad_screens": broad_screens}}
    options[color_transfer.apply] = {"reference": reference, "spread": fill is None}
    options[blend_invert.apply] = {"reference": reference, "untouched": untouched}
    out = img
    report = FilterReport.empty(img.shape)
    for index, (name, detect, stage) in enumerate(STEPS, start=1):
        for detection in _listed(detect(out)):
            report = report.with_detection(detection)
        out, report = stage(out, report, **options.get(stage, {}))
        if folder is not None:
            save_png(out, folder / f"{index:02d}_{name}.png")
    if marked is not None:
        share = float(marked.mean())
        mark = Detection("marked", {"share": round(share, 4)}, 1.0, mask=marked)
        report = report.with_lost(marked).with_detection(mark)
        report = report.with_note(f"marked: {share:.1%} of the picture marked to repaint (--mask)")
    out, report = repaint.apply(out, report, fill)
    if folder is not None and "fill" in report.stages:
        save_png(out, folder / f"{len(STEPS) + 1:02d}_fill.png")
    if folder is not None:
        save_png(
            report.lost_info_mask.astype(np.float32)[..., None].repeat(3, axis=2),
            folder / "lost.png",
        )
        (folder / "report.json").write_text(json.dumps(summary(report), indent=2), encoding="utf-8")
    return out, report


def _found(img: np.ndarray, original: np.ndarray, score: float, folder: Path | None):
    """The reference is the very picture this was made from: the answer is that original."""
    report = FilterReport.empty(img.shape).with_stage("found_original")
    agreement = match.tile_agreement(original, img)
    report = report.with_detection(
        Detection(
            "found_original",
            {"match": round(score, 3), "tiles_median": round(float(np.median(agreement)), 3)},
            1.0,
        )
    ).with_note(
        f"found_original: the reference is the very picture this was made from (lined up at "
        f"{score:.2f}, its parts agree {np.median(agreement):.2f}): the result is that original, "
        "nothing undone or guessed. Credit its source."
    )
    if folder is not None:
        save_png(original, folder / "01_found_original.png")
        save_png(np.zeros_like(original), folder / "lost.png")
        (folder / "report.json").write_text(json.dumps(summary(report), indent=2), encoding="utf-8")
    return original, report


WORTH_A_LOOK = (
    "confidence",
    "not undone",
    "pass --reference",
    "--untouched",
    "repainted",
    "a guess",
)


def worth_a_look(note: str) -> bool:
    """Whether a note says something was guessed, left undone or is unsure: shown first."""
    return any(words in note for words in WORTH_A_LOOK)


def save_result(out: np.ndarray, report: FilterReport, path: str | Path) -> None:
    """The restored PNG, saying what was done to it (io.save_restored): the stages, the learned
    models that changed pixels, and every region a workflow painted, with its workflow and seed."""
    models = ["SCUNet (denoise)"] if report.find("learned_denoise") is not None else []
    painted = report.find("ai_generated")
    regions = [] if painted is None else painted.params["regions"]
    ai_regions = [
        {"bbox": box, "workflow": painted.params["workflow"], "seed": painted.params["seed"]}
        for box in regions
    ]
    save_restored(out, path, stages=report.stages, ai_regions=ai_regions, models=models)


def summary(report: FilterReport) -> dict:
    """report.to_dict() without the long per-peak lists (report.json, `unfilter restore`)."""
    out = report.to_dict()
    for entry in out["detections"]:
        entry["params"] = {k: v for k, v in entry["params"].items() if k != "peaks"}
    return out
