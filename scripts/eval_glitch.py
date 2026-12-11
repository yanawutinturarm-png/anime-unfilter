"""Evaluate the glitch stage (detect.glitch_rows + inverse.glitch) on real clean frames.

    uv run python scripts/eval_glitch.py [--n 80] [--seed 0] [--keep 4]

Each sample is a random 256-512 px crop of a data/clean/ frame with synth.glitch_bars, one of
four kinds in turn: separate bars in all channels, separate one-channel bars, separate mixed,
and overlapping bars as the filter draws them itself (the cyber preset's). Fills are wrap /
smear / black at random. Scores only rows the shift visibly changed (a flat row looks the
same at any shift). Clean crops and whole frames count false alarms. Writes
runs/<ts>_glitch/report.md and sheet.png (clean | glitched | bands found, true | found
strips on the right | restored | diff x4 | lost), the first --keep samples plus the 2 worst.
"""

import argparse
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from unfilter.cli import make_output_safe
from unfilter.detect import glitch_rows
from unfilter.evaluate import IMAGE_SUFFIXES, random_square
from unfilter.inverse import glitch
from unfilter.io import load_image, save_png
from unfilter.metrics import psnr
from unfilter.report import CONFIDENT, Detection, FilterReport
from unfilter.synth.filters import glitch_bars
from unfilter.viz import bands_overlay, contact_sheet, overlay_mask

FULL_FRAMES = 10
KINDS = ("separate all", "separate one-channel", "separate mixed", "overlapping")
FILLS = ("wrap", "smear", "black")
VISIBLE = 2 / 255  # mean change a shift must make to a row to count


@dataclass
class Row:
    index: int
    frame: str
    kind: str
    bars: int
    recovered: float  # visibly shifted rows given their shift back (within 1 px)
    false: float  # unshifted rows given a visible wrong shift
    psnr_before: float
    psnr_after: float
    seconds: float
    per_fill: dict = field(default_factory=dict)  # fill -> (recovered rows, rows)


def separate_bars(rng: np.random.Generator, count: int, height: int, channels) -> list[dict]:
    """Bars as glitch_bars draws them (4-60 px tall, 4-80 px shift) that do not touch."""
    bars, taken = [], np.zeros(height, dtype=bool)
    for _ in range(200):
        if len(bars) == count:
            break
        tall = int(rng.integers(4, 61))
        top = int(rng.integers(0, height - tall))
        if taken[max(0, top - 3) : top + tall + 3].any():
            continue
        taken[top : top + tall] = True
        size = int(rng.integers(4, 81))
        bars.append(
            {
                "y": (top + 0.5) / height,
                "height": tall,
                "shift": size if rng.random() < 0.5 else -size,
                "channel": str(rng.choice(channels)),
                "fill": str(rng.choice(FILLS)),
            }
        )
    return bars


def as_bands(bars: list[dict], height: int, width: int) -> list[dict]:
    """The bars as glitch_bars applies them, written as bands (confidence 1)."""
    out = []
    for bar in bars:
        top = min(int(bar["y"] * height), height - 1)
        shift = int(np.clip(bar["shift"], -(width - 1), width - 1))
        out.append(
            {
                "top": top,
                "bottom": min(top + bar["height"], height),
                "shift": shift,
                "channel": bar["channel"],
                "confidence": 1.0,
                "fill": bar["fill"],
            }
        )
    return out


def visible(clean: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """(H, 3): shifting this row of the clean picture by this much changes it noticeably."""
    out = np.zeros(shifts.shape, dtype=bool)
    for row, c in zip(*np.nonzero(shifts), strict=True):
        moved = np.roll(clean[row, :, c], shifts[row, c])
        out[row, c] = np.abs(moved - clean[row, :, c]).mean() > VISIBLE
    return out


def restore(img: np.ndarray):
    started = time.perf_counter()
    report = FilterReport.empty(img.shape)
    found = glitch_rows.detect(img)
    if found is not None:
        report = report.with_detection(found)
    out, report = glitch.apply(img, report)
    return out, report, found, time.perf_counter() - started


def make_bars(rng: np.random.Generator, kind: str, height: int) -> list[dict]:
    if kind == "overlapping":
        return glitch_bars.sample_params(rng)["bars"]
    channels = {
        "separate all": ["all"],
        "separate one-channel": ["r", "g", "b"],
        "separate mixed": ["all", "all", "r", "g", "b"],
    }[kind]
    return separate_bars(rng, int(rng.integers(3, 7)), height, channels)


def run_sample(files: list[Path], seed: int, index: int):
    rng = np.random.default_rng([seed, index])
    path = files[int(rng.integers(len(files)))]
    clean = random_square(load_image(path), rng, 256, 512)
    kind = KINDS[index % len(KINDS)]
    bars = make_bars(rng, kind, clean.shape[0])
    glitched = glitch_bars.apply(clean, None, bars=bars)
    return path, kind, clean, bars, glitched, *restore(glitched.img)


def score(index, path, kind, clean, bars, glitched, out, report, found, seconds) -> Row:
    height, width = clean.shape[:2]
    truth_bands = as_bands(bars, height, width)
    truth = glitch_rows.offsets(Detection("glitch_bars", {"bands": truth_bands}, 1.0), height)
    got = glitch_rows.offsets(found, height)
    moved = truth != 0
    seen = moved & visible(clean, truth)
    right = np.abs(got - truth) <= 1
    false = ~moved & (got != 0)
    false &= visible(clean, np.where(false, got, 0))
    per_fill = {}
    for band in truth_bands:
        channels = [0, 1, 2] if band["channel"] == "all" else ["rgb".index(band["channel"])]
        rows = slice(band["top"], band["bottom"])
        mask = seen[rows][:, channels]
        hit, total = per_fill.get(band["fill"], (0, 0))
        per_fill[band["fill"]] = (
            hit + int(right[rows][:, channels][mask].sum()),
            total + int(mask.sum()),
        )
    kept = ~(glitched.lost_mask | report.lost_info_mask)
    return Row(
        index,
        path.name,
        kind,
        len(bars),
        float(right[seen].mean()) if seen.any() else 1.0,
        float(false[~moved].mean()) if (~moved).any() else 0.0,
        psnr(clean, glitched.img, kept),
        psnr(clean, out, kept),
        seconds,
        per_fill,
    )


def sheet_row(row: Row, clean, bars, glitched, out, report, found, prefix=""):
    height, width = clean.shape[:2]
    title = (
        f"{prefix}#{row.index} {row.frame}  {row.kind}, {row.bars} bars  rows back "
        f"{row.recovered:.0%}, false {row.false:.1%}  PSNR {row.psnr_before:.1f} -> "
        f"{row.psnr_after:.1f} dB"
    )
    bands = [] if found is None else found.params["bands"]
    diff = np.clip(np.abs(out - clean) * 4, 0, 1)
    return title, [
        ("clean", clean),
        ("glitched", glitched.img),
        (
            "bands found (strips: true | found)",
            bands_overlay(glitched.img, bands, as_bands(bars, height, width)),
        ),
        ("restored", out),
        ("|restored - clean| x4", diff),
        ("lost (red)", overlay_mask(out, report.lost_info_mask)),
    ]


def false_alarms(files: list[Path], seed: int, n: int):
    """On n clean crops + whole frames: (any band, bands acted on, worst PSNR vs untouched)."""
    rng = np.random.default_rng([seed, 77])
    any_band, acted, worst, examples = 0, 0, float("inf"), []
    for index in range(n + FULL_FRAMES):
        frame = load_image(files[int(rng.integers(len(files)))])
        clean = frame if index >= n else random_square(frame, rng, 256, 512)
        out, report, found, _ = restore(clean)
        if found is not None:
            any_band += 1
            examples.append(
                (
                    index,
                    [
                        (b["top"], b["bottom"], b["shift"], b["channel"], b["confidence"])
                        for b in found.params["bands"]
                    ],
                )
            )
        if "glitch" in report.stages:
            acted += 1
            worst = min(worst, psnr(clean, out))
    return any_band, acted, worst, examples


def summary(rows: list[Row], label: str) -> list[str]:
    if not rows:
        return []
    gains = [r.psnr_after - r.psnr_before for r in rows]
    whole = sum(r.psnr_after == float("inf") or r.psnr_after > 40 for r in rows)
    return [
        f"| {label} | {len(rows)} | {np.mean([r.recovered for r in rows]):.1%} "
        f"(min {min(r.recovered for r in rows):.0%}) | {np.mean([r.false for r in rows]):.2%} | "
        f"{np.median([r.psnr_before for r in rows]):.1f} -> "
        f"{np.median([min(r.psnr_after, 99) for r in rows]):.1f} | "
        f"{whole}/{len(rows)} | {np.median(gains) if np.isfinite(np.median(gains)) else 99:+.1f} |"
    ]


def main() -> int:
    make_output_safe()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clean-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--keep", type=int, default=4)
    args = parser.parse_args()

    files = sorted(p for p in args.clean_dir.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        print(f"no images in {args.clean_dir}")
        return 1
    run_dir = Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_glitch"
    rows, sheet = [], []
    for index in range(args.n):
        sample = run_sample(files, args.seed, index)
        path, kind, clean, bars, glitched, out, report, found, seconds = sample
        row = score(index, path, kind, clean, bars, glitched, out, report, found, seconds)
        rows.append(row)
        if index < args.keep:
            sheet.append(sheet_row(row, clean, bars, glitched, out, report, found))
        if (index + 1) % 20 == 0:
            print(f"  {index + 1}/{args.n}", flush=True)
    worst = sorted(rows, key=lambda r: r.recovered)[:2]
    for row in worst:
        if row.index >= args.keep:
            _, _, clean, bars, glitched, out, report, found, _ = run_sample(
                files, args.seed, row.index
            )
            sheet.append(sheet_row(row, clean, bars, glitched, out, report, found, "WORST "))

    any_band, acted, worst_fa, examples = false_alarms(files, args.seed, args.n)
    frame = load_image(files[0])
    bars = [{"y": 0.3, "height": 40, "shift": 60, "channel": "all", "fill": "wrap"}]
    _, _, _, frame_seconds = restore(glitch_bars.apply(frame, None, bars=bars).img)
    fills = {}
    for row in rows:
        for fill, (hit, total) in row.per_fill.items():
            fills[fill] = (fills.get(fill, (0, 0))[0] + hit, fills.get(fill, (0, 0))[1] + total)
    total = args.n + FULL_FRAMES
    lines = [
        "# Glitch bars on real frames",
        "",
        f"- frames: {len(files)} in {args.clean_dir}; {args.n} crops 256-512 px; seed {args.seed}",
        "- filter: synth.glitch_bars (4-60 px tall, 4-80 px shift, wrap / smear / black)",
        f"- scored: rows the shift visibly changed (mean change > {VISIBLE * 255:.0f}/255)",
        "",
        "| case | crops | rows back (mean, min) | false rows | PSNR kept, median dB | "
        "whole (> 40 dB) | gain median |",
        "|---|---|---|---|---|---|---|",
        *[line for kind in KINDS for line in summary([r for r in rows if r.kind == kind], kind)],
        *summary(rows, "**all**"),
        "",
        "## Rows back by fill",
        *[
            f"- {fill}: {hit / max(count, 1):.1%} of {count} rows"
            for fill, (hit, count) in sorted(fills.items())
        ],
        "",
        f"## False alarms ({args.n} clean crops + {FULL_FRAMES} whole frames)",
        f"- any band: {any_band}/{total}; acted on (confidence >= {CONFIDENT}): {acted}/{total}"
        + ("" if acted == 0 else f"; worst PSNR vs untouched {worst_fa:.1f} dB"),
        *[f"- picture {i}: {bands}" for i, bands in examples[:8]],
        "",
        "## Time",
        f"- crop: median {np.median([r.seconds for r in rows]) * 1000:.0f} ms, "
        f"max {max(r.seconds for r in rows) * 1000:.0f} ms",
        f"- one whole {frame.shape[1]}x{frame.shape[0]} frame (detect + undo, CPU): "
        f"{frame_seconds:.2f} s",
        "",
        "## Worst",
        *[
            f"- #{r.index} {r.frame} ({r.kind}, {r.bars} bars): rows back {r.recovered:.0%}, "
            f"PSNR {r.psnr_before:.1f} -> {r.psnr_after:.1f} dB"
            for r in worst
        ],
    ]
    text = "\n".join(lines) + "\n"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.md").write_text(text, encoding="utf-8")
    save_png(contact_sheet(sheet, cell_height=240), run_dir / "sheet.png")
    print(text)
    print(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
