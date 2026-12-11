"""Evaluate FFT descreen (detect.fft_peaks + inverse.notch) on real clean frames.

    uv run python scripts/eval_descreen.py [--n 60] [--seed 0] [--keep 3]

Each sample is a random 256-512 px crop of a data/clean/ frame with synth.halftone,
synth.scanlines or synth.am_halftone (random params), then detected and removed. An AM
screen loses detail finer than its cells, so it is also scored against the best possible
result: the clean crop low-passed to the true screen's zone. Unfiltered crops and whole
frames count false alarms. Writes runs/<ts>_descreen/report.md and sheet.png
(clean | filtered | restored | diff x4 | spectrum with peaks), --keep per filter + 2 worst.
"""

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage

from unfilter.cli import make_output_safe
from unfilter.detect import fft_peaks
from unfilter.evaluate import IMAGE_SUFFIXES, random_square
from unfilter.inverse import descreen, notch
from unfilter.io import load_image, save_png
from unfilter.metrics import delta_e, psnr, ssim
from unfilter.report import FilterReport
from unfilter.synth.color import lum
from unfilter.synth.filters import am_halftone, halftone, scanlines
from unfilter.viz import contact_sheet, spectrum_image

FILTERS = {"halftone": halftone, "scanlines": scanlines, "am_halftone": am_halftone}
DETECTED_AS = {"halftone": "halftone", "scanlines": "scanlines", "am_halftone": "halftone"}
FULL_FRAMES = 10  # whole 720p frames in the false-alarm count, besides the crops


@dataclass
class Row:
    kind: str
    index: int
    frame: str
    params: dict
    found: bool  # a confident detection of the right type
    period_error: float
    angle_error: float
    ssim_before: float
    ssim_after: float
    psnr_before: float
    psnr_after: float
    de_before: float
    de_after: float
    ringing_gap: float  # dB: rest of picture minus the 3 px band beside dark lines
    fallback: bool  # Gaussian notch used after the fold
    seconds: float
    descreened: bool  # the AM low-pass ran (wanted for am_halftone only)
    ideal_psnr: float  # am_halftone: vs the clean crop low-passed to the true zone, inside


def restore(img: np.ndarray):
    started = time.perf_counter()
    report = FilterReport.empty(img.shape)
    for detection in fft_peaks.detect(img):
        report = report.with_detection(detection)
    restored, report = notch.apply(img, report)
    return restored, report, time.perf_counter() - started


def run_sample(files: list[Path], seed: int, kind: str, index: int):
    """Same (seed, kind, index) -> same crop and params: worst rows can be re-made later."""
    rng = np.random.default_rng([seed, list(FILTERS).index(kind), index])
    path = files[int(rng.integers(len(files)))]
    clean = random_square(load_image(path), rng, 256, 512)
    filtered = FILTERS[kind].apply(clean, rng)
    restored, report, seconds = restore(filtered.img)
    return path, clean, filtered, restored, report, seconds


def angle_gap(a: float, b: float, turn: float) -> float:
    return abs((a - b + turn / 2) % turn - turn / 2)


def ringing_gap(clean: np.ndarray, restored: np.ndarray) -> float:
    dark = lum(clean) < 0.15
    near = ndimage.binary_dilation(dark, iterations=3)
    band, rest = near & ~dark, ~near
    if band.sum() < 100 or rest.sum() < 100:
        return float("nan")
    return psnr(clean, restored, rest) - psnr(clean, restored, band)


def screen_basis(params: dict):
    """True frequencies of an am_halftone screen (square, then stretched by aspect in y)."""
    t = np.deg2rad(params["angle"])
    aspect, period = params["aspect"], params["period"]
    return (
        np.array([np.cos(t), np.sin(t) / aspect]) / period,
        np.array([-np.sin(t), np.cos(t) / aspect]) / period,
    )


def same_lattice(found_f1, found_f2, true_f1, true_f2, tol: float = 0.05) -> bool:
    found = np.array([found_f1, found_f2]).T
    coefficients = np.linalg.solve(found, np.array([true_f1, true_f2]).T)
    whole = np.round(coefficients)
    return bool(
        np.allclose(coefficients, whole, atol=tol) and abs(abs(np.linalg.det(whole)) - 1) < 1e-9
    )


def score(kind, index, path, clean, filtered, restored, report, seconds) -> Row:
    want = DETECTED_AS[kind]
    matches = [d for d in report.detections if d.type == want and d.confident]
    best = max(matches, key=lambda d: d.confidence) if matches else None
    period_error = angle_error = ideal = float("nan")
    if best is not None and kind == "am_halftone":
        p = best.params
        found = p["f2"] is not None and same_lattice(
            p["f1"], p["f2"], *screen_basis(filtered.params)
        )
        period_error = 0.0 if found else float("inf")
    elif best is not None:
        period_error = abs(best.params["period"] - filtered.params["period"])
        if kind == "halftone":
            angle_error = angle_gap(best.params["angle"], filtered.params["angle"], 90.0)
    if kind == "am_halftone":
        cell = filtered.params["period"] * filtered.params["aspect"]
        inside = ndimage.binary_erosion(filtered.lost_mask, iterations=int(2 * cell))
        if inside.any():
            target = descreen.zone_lowpass(clean, *screen_basis(filtered.params))
            ideal = psnr(target, restored, inside)
    kept = ~report.lost_info_mask
    if not kept.any():
        kept = np.ones_like(kept)  # all of it is screen: compare everything
    return Row(
        kind,
        index,
        path.name,
        filtered.params,
        best is not None,
        period_error,
        angle_error,
        ssim(clean, filtered.img),
        ssim(clean, restored),
        psnr(clean, filtered.img, kept),
        psnr(clean, restored, kept),
        delta_e(clean, filtered.img, kept).mean,
        delta_e(clean, restored, kept).mean,
        ringing_gap(clean, restored),
        any("Gaussian notch" in note for note in report.notes),
        seconds,
        "descreen" in report.stages,
        ideal,
    )


def sheet_row(row: Row, clean, filtered, restored, report, prefix=""):
    p = row.params
    what = f"period {p['period']}" + (f" angle {p['angle']}" if "angle" in p else "")
    if row.kind == "am_halftone":
        what += f" aspect {p['aspect']} " + ("local" if p["region"] else "whole")
    title = (
        f"{prefix}{row.kind} #{row.index} {row.frame}  {what}  "
        f"SSIM {row.ssim_before:.3f} -> {row.ssim_after:.3f}"
    )
    diff = np.clip(np.abs(clean - restored) * 4, 0, 1)
    return title, [
        ("clean", clean),
        ("filtered", filtered.img),
        ("restored", restored),
        ("|diff| x4", diff),
        ("spectrum + peaks", spectrum_image(filtered.img, report.detections)),
    ]


def false_alarms(files: list[Path], seed: int, n: int) -> tuple[int, int, float, int]:
    """On n crops + FULL_FRAMES whole frames: (images with a confident pattern, with only
    uncertain ones, worst SSIM after wrongly removing, images an AM descreen would blur)."""
    rng = np.random.default_rng([seed, 99])
    confident = uncertain = blurred = 0
    worst = 1.0
    for index in range(n + FULL_FRAMES):
        frame = load_image(files[int(rng.integers(len(files)))])
        clean = frame if index >= n else random_square(frame, rng, 256, 512)
        detections = [d for d in fft_peaks.detect(clean) if d.type in ("halftone", "scanlines")]
        if any(d.confident for d in detections):
            confident += 1
            blurred += any(d.confident and d.params.get("am") for d in detections)
            report = FilterReport.empty(clean.shape)
            for d in detections:
                report = report.with_detection(d)
            worst = min(worst, ssim(clean, notch.apply(clean, report)[0]))
        elif detections:
            uncertain += 1
    return confident, uncertain, worst, blurred


def full_frame(files: list[Path]) -> tuple[str, float, float, float]:
    """Both overlays on one whole frame: (size, seconds, SSIM before, SSIM after)."""
    frame = load_image(files[0])
    rng = np.random.default_rng(0)
    img = halftone.apply(frame, rng).img
    img = scanlines.apply(img, rng).img
    restored, _, seconds = restore(img)
    return f"{frame.shape[1]}x{frame.shape[0]}", seconds, ssim(frame, img), ssim(frame, restored)


def stats(values) -> str:
    v = np.asarray([x for x in values if np.isfinite(x)])
    if not len(v):
        return "n/a"
    return f"median {np.median(v):.3f}, p5 {np.percentile(v, 5):.3f}, min {v.min():.3f}"


def main() -> int:
    make_output_safe()  # Thai Windows pipes are cp874
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=60, help="samples per filter")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clean-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--keep", type=int, default=3, help="samples per filter on the sheet")
    args = parser.parse_args()

    files = sorted(p for p in args.clean_dir.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        print(f"no images in {args.clean_dir}")
        return 1
    run_dir = Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_descreen"
    lines = [
        "# FFT descreen on real frames",
        "",
        f"- frames: {len(files)} in {args.clean_dir}; {args.n} crops 256-512 px per filter; "
        f"seed {args.seed}",
        "- filters: synth.halftone (period 4-12 px, any angle, strength 0.2-0.6, 30% coloured), "
        "synth.scanlines (period 2-6 px, strength 0.1-0.5), synth.am_halftone (period 4-12, "
        "any angle, half stretched 1.1-1.5x, opacity 0.6-1, half on a box)",
    ]
    sheet = []
    for kind in FILTERS:
        rows = []
        for index in range(args.n):
            result = run_sample(files, args.seed, kind, index)
            row = score(kind, index, *result)
            rows.append(row)
            if index < args.keep:
                sheet.append(sheet_row(row, *result[1:5]))
            if (index + 1) % 20 == 0:
                print(f"  {kind}: {index + 1}/{args.n}", flush=True)
        worst = sorted(rows, key=lambda r: r.ssim_after)[:2]
        for row in worst:
            if row.index >= args.keep:
                result = run_sample(files, args.seed, kind, row.index)
                sheet.append(sheet_row(row, *result[1:5], prefix="WORST "))
        found = [r for r in rows if r.found]
        lines += ["", f"## {kind}", f"- found (confident, right type): {len(found)}/{args.n}"]
        descreened = sum(r.descreened for r in rows)
        lines.append(f"- AM descreen (low-pass) used: {descreened}/{args.n}")
        if kind == "am_halftone":
            right = sum(np.isfinite(r.period_error) for r in rows if r.found)
            ideal = [r.ideal_psnr for r in rows if np.isfinite(r.ideal_psnr)]
            lines += [
                f"- lattice right (same lattice as the true screen): {right}/{args.n}",
                f"- PSNR vs best possible (zone low-pass of clean), inside: {stats(ideal)}",
                f"- > 30 dB: {np.mean(np.array(ideal) > 30):.1%}",
            ]
        elif found:
            errors = [r.period_error for r in found]
            lines.append(
                f"- period error px: median {np.median(errors):.4f}, max {max(errors):.4f}"
            )
        if kind == "halftone" and found:
            errors = [r.angle_error for r in found]
            lines.append(
                f"- angle error deg: median {np.median(errors):.3f}, max {max(errors):.3f}"
            )
        lines += [
            f"- SSIM filtered: {stats([r.ssim_before for r in rows])}",
            f"- SSIM restored: {stats([r.ssim_after for r in rows])}",
            f"- SSIM > 0.93 after: {np.mean([r.ssim_after > 0.93 for r in rows]):.1%}",
            f"- PSNR median: {np.median([r.psnr_before for r in rows]):.1f} -> "
            f"{np.median([r.psnr_after for r in rows]):.1f} dB",
            f"- Delta E00 mean: {np.mean([r.de_before for r in rows]):.2f} -> "
            f"{np.mean([r.de_after for r in rows]):.2f}",
            f"- ringing gap (rest minus line-art band, dB): median "
            f"{np.nanmedian([r.ringing_gap for r in rows]):+.1f}, "
            f"worst {np.nanmax([r.ringing_gap for r in rows]):+.1f}",
            f"- Gaussian-notch fallback used: {sum(r.fallback for r in rows)}/{args.n}",
            f"- time per crop: median {np.median([r.seconds for r in rows]):.2f} s, "
            f"max {max(r.seconds for r in rows):.2f} s",
            "- worst: "
            + "; ".join(
                f"#{r.index} {r.frame} {r.params} SSIM {r.ssim_before:.3f} -> {r.ssim_after:.3f}"
                for r in worst
            ),
        ]
    confident, uncertain, worst_fa, blurred = false_alarms(files, args.seed, args.n)
    size, seconds, before, after = full_frame(files)
    total = args.n + FULL_FRAMES
    lines += [
        "",
        f"## False alarms ({args.n} unfiltered crops + {FULL_FRAMES} whole frames)",
        f"- confident halftone/scanlines (would be removed): {confident}/{total}",
        f"- of those, an AM descreen (blur): {blurred}/{total}",
        f"- uncertain only (a note): {uncertain}/{total}",
        "- worst SSIM after wrongly removing: " + ("n/a" if confident == 0 else f"{worst_fa:.3f}"),
        "",
        "## One full frame, halftone + scanlines together",
        f"- {size}: {seconds:.1f} s (detect + notch, CPU); SSIM {before:.3f} -> {after:.3f}",
    ]
    report = "\n".join(lines) + "\n"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    save_png(contact_sheet(sheet, cell_height=200), run_dir / "sheet.png")
    print(report)
    print(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
