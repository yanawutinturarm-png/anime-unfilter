"""Evaluate channel alignment (detect.channel_shift + inverse.align) on real clean frames.

    uv run python scripts/eval_align.py [--n 100] [--seed 0] [--keep 6]

Each sample is a random 256-512 px crop of a data/clean/ frame, split with synth.rgb_split
(random shifts in [-8, 8] px), then detected and aligned. Also runs the detector on unsplit
crops to count false alarms. Writes runs/<ts>_align/report.md and sheet.png
(clean | split | aligned | diff x4 | lost), the first --keep samples plus the 2 worst.
"""

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from unfilter.cli import make_output_safe
from unfilter.detect import channel_shift
from unfilter.evaluate import IMAGE_SUFFIXES, random_square
from unfilter.inverse import align
from unfilter.io import load_image, save_png
from unfilter.metrics import delta_e, psnr
from unfilter.report import FilterReport
from unfilter.synth.filters import rgb_split
from unfilter.viz import contact_sheet, overlay_mask

KEYS = ("shift_r", "shift_b")


@dataclass
class Row:
    index: int
    frame: str
    error: float  # worst of the 4 shift components, px
    confidence: float
    psnr_before: float
    psnr_after: float
    de_before: float
    de_after: float
    seconds: float


def run_sample(files: list[Path], seed: int, index: int):
    """Same (seed, index) -> same crop and shifts: the worst rows can be re-made later."""
    rng = np.random.default_rng([seed, index])
    path = files[int(rng.integers(len(files)))]
    clean = random_square(load_image(path), rng, 256, 512)
    split = rgb_split.apply(clean, rng)
    started = time.perf_counter()
    detection = channel_shift.detect(split.img)
    report = FilterReport.empty(clean.shape)
    if detection is not None:
        report = report.with_detection(detection)
    aligned, report = align.apply(split.img, report)
    seconds = time.perf_counter() - started
    return path, clean, split, detection, aligned, report, seconds


def score(index, path, clean, split, detection, aligned, report, seconds) -> Row:
    if detection is None:
        error, confidence = float("inf"), 0.0
    else:
        error = max(
            float(np.max(np.abs(np.subtract(detection.params[k], split.params[k])))) for k in KEYS
        )
        confidence = detection.confidence
    kept = ~(split.lost_mask | report.lost_info_mask)  # same region before and after
    return Row(
        index,
        path.name,
        error,
        confidence,
        psnr(clean, split.img, kept),
        psnr(clean, aligned, kept),
        delta_e(clean, split.img, kept).mean,
        delta_e(clean, aligned, kept).mean,
        seconds,
    )


def false_alarms(files: list[Path], seed: int, n: int) -> tuple[int, int, float]:
    """(confident detections, uncertain ones, worst PSNR after align) on unsplit crops."""
    rng = np.random.default_rng([seed, 999_999])
    confident = uncertain = 0
    worst = float("inf")
    for _ in range(n):
        clean = random_square(load_image(files[int(rng.integers(len(files)))]), rng, 256, 512)
        detection = channel_shift.detect(clean)
        if detection is None:
            continue
        if not detection.confident:
            uncertain += 1
            continue
        confident += 1
        report = FilterReport.empty(clean.shape).with_detection(detection)
        aligned, report = align.apply(clean, report)
        worst = min(worst, psnr(clean, aligned, ~report.lost_info_mask))
    return confident, uncertain, worst


def full_frame_seconds(files: list[Path]) -> tuple[str, float]:
    frame = load_image(files[0])
    split = rgb_split.apply(frame, np.random.default_rng(0))
    started = time.perf_counter()
    detection = channel_shift.detect(split.img)
    align.apply(split.img, FilterReport.empty(frame.shape).with_detection(detection))
    return f"{frame.shape[1]}x{frame.shape[0]}", time.perf_counter() - started


def sheet_row(index, path, clean, split, detection, aligned, report, _seconds, row: Row):
    lost = split.lost_mask | report.lost_info_mask
    diff = np.clip(np.abs(clean - aligned) * 4, 0, 1)
    title = (
        f"#{index} {path.name}  err {row.error:.2f} px  conf {row.confidence:.2f}  "
        f"PSNR {row.psnr_before:.1f} -> {row.psnr_after:.1f} dB"
    )
    cells = [
        ("clean", clean),
        ("split", split.img),
        ("aligned", aligned),
        ("|diff| x4", diff),
        ("lost (red)", overlay_mask(aligned, lost)),
    ]
    return title, cells


def pct(values, q) -> float:
    return float(np.percentile(values, q))


def main() -> int:
    make_output_safe()  # Thai Windows pipes are cp874
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=100, help="split samples")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clean-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--keep", type=int, default=6, help="samples shown on the sheet")
    args = parser.parse_args()

    files = sorted(p for p in args.clean_dir.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        print(f"no images in {args.clean_dir}")
        return 1
    run_dir = Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_align"
    rows, sheet = [], []
    for index in range(args.n):
        result = run_sample(files, args.seed, index)
        row = score(index, *result)
        rows.append(row)
        if index < args.keep:
            sheet.append(sheet_row(index, *result, row))
        if (index + 1) % 25 == 0:
            print(f"  {index + 1}/{args.n} samples", flush=True)
    worst = sorted(rows, key=lambda r: r.error, reverse=True)[:2]
    for row in worst:
        if row.index >= args.keep:
            result = run_sample(files, args.seed, row.index)
            title, cells = sheet_row(row.index, *result, row)
            sheet.append(("WORST " + title, cells))

    errors = np.array([r.error for r in rows])
    found = np.isfinite(errors)
    gain = np.array([r.psnr_after - r.psnr_before for r in rows])
    fa_confident, fa_uncertain, fa_worst = false_alarms(files, args.seed, args.n)
    size, frame_seconds = full_frame_seconds(files)
    lines = [
        "# Channel alignment on real frames",
        "",
        f"- frames: {len(files)} in {args.clean_dir}; {args.n} crops 256-512 px; seed {args.seed}",
        "- filter: synth.rgb_split, R and B shifted by random [-8, 8] px per axis",
        "",
        "## Shift recovery (worst of 4 components per crop)",
        f"- detected: {found.sum()}/{args.n}; confident: "
        f"{sum(r.confidence >= 0.5 for r in rows)}/{args.n}",
        f"- error px: mean {errors[found].mean():.3f}, p95 {pct(errors[found], 95):.3f}, "
        f"max {errors[found].max():.3f}",
        f"- within 0.5 px: {np.mean(errors <= 0.5):.1%}",
        "",
        "## Image quality (kept region, clean vs image)",
        "| | median | p5 | min |",
        "|---|---|---|---|",
        "| PSNR split (dB) | "
        + " | ".join(f"{f([r.psnr_before for r in rows]):.1f}" for f in _stats())
        + " |",
        "| PSNR aligned (dB) | "
        + " | ".join(f"{f([r.psnr_after for r in rows]):.1f}" for f in _stats())
        + " |",
        f"- PSNR > 35 dB after align: {np.mean([r.psnr_after > 35 for r in rows]):.1%}; "
        f"gain median {np.median(gain):+.1f} dB",
        f"- Delta E00 mean: split {np.mean([r.de_before for r in rows]):.2f} -> "
        f"aligned {np.mean([r.de_after for r in rows]):.2f}",
        "",
        f"## False alarms ({args.n} unsplit crops)",
        f"- confident detection (would be corrected): {fa_confident}/{args.n}",
        f"- uncertain detection (only a note): {fa_uncertain}/{args.n}",
        "- worst PSNR after wrongly aligning: "
        + ("n/a" if fa_confident == 0 else f"{fa_worst:.1f} dB"),
        "",
        "## Time (detect + align, CPU)",
        f"- per crop: median {np.median([r.seconds for r in rows]) * 1000:.0f} ms, "
        f"max {max(r.seconds for r in rows) * 1000:.0f} ms",
        f"- one full {size} frame: {frame_seconds:.2f} s",
        "",
        "## Worst crops",
        *[
            f"- #{r.index} {r.frame}: err {r.error:.2f} px, conf {r.confidence:.2f}, "
            f"PSNR {r.psnr_before:.1f} -> {r.psnr_after:.1f} dB"
            for r in worst
        ],
    ]
    report = "\n".join(lines) + "\n"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    save_png(contact_sheet(sheet, cell_height=200), run_dir / "sheet.png")
    print(report)
    print(run_dir)
    return 0


def _stats():
    return (np.median, lambda v: pct(v, 5), np.min)


if __name__ == "__main__":
    sys.exit(main())
