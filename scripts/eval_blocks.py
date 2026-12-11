"""Evaluate the colour-block stage (detect.regions + inverse.blend_invert) on real frames.

    uv run python scripts/eval_blocks.py [--n 100] [--seed 0] [--keep 4]

Each sample is a random 256-512 px crop of a data/clean/ frame through the eva_blocks preset
(3-6 grid cells: gray / multiply / overlay / colour, then grain and JPEG). Scored on the
"kept" pixels (what the filters left recoverable) per region type, for: the input as it is
(= the stage's default: not told which part is untouched, it changes no colour), guessing the
untouched region (the largest coloured one), told it (a point deep in the truly untouched
part, as the owner would give with --untouched) with the regions found and with the true
block edges, and the oracle (the true modes and parameters undone: the ceiling while grain and
JPEG stay). Also: block edges found, the modes fitted, clean crops and frames changed, and the
time for a 1024 px picture. Writes runs/<ts>_blocks/report.md and sheet.png (the first --keep
samples + the 2 worst when told).
"""

import argparse
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from unfilter.cli import make_output_safe
from unfilter.detect import regions
from unfilter.evaluate import IMAGE_SUFFIXES, make_samples, random_square, untouched_point
from unfilter.inverse import blend_invert
from unfilter.io import load_image, save_png
from unfilter.metrics import delta_e, psnr
from unfilter.report import Detection, FilterReport
from unfilter.synth.base import box_slices
from unfilter.synth.color import lum, set_lum
from unfilter.synth.filters.blend_overlay import blend
from unfilter.viz import contact_sheet, overlay_mask

FULL_FRAMES = 10
VERSIONS = ("input", "guessing", "told", "told, true edges", "oracle")
KINDS = ("untouched", "multiply", "overlay", "color", "gray")
GRID = np.linspace(0, 1, 2049, dtype=np.float32)


def oracle(img: np.ndarray, steps: list[dict]) -> np.ndarray:
    """Every block undone with its TRUE mode and parameters (grain and JPEG stay)."""
    out = img.copy()
    for step in reversed(steps):
        p = step["params"]
        if step["filter"] not in ("blend_overlay", "color_blend"):
            continue
        rows, cols = box_slices(p["box"], img.shape)
        y = out[rows, cols]
        if step["filter"] == "color_blend":
            layer = set_lum(np.broadcast_to(np.float32(p["color"]), y.shape), lum(y))
            undone = (y - p["opacity"] * layer) / max(1 - p["opacity"], 1e-3)
            out[rows, cols] = np.clip(undone, 0, 1)
            continue
        for c in range(3):
            colour = np.float32(p["color"][c])
            curve = GRID + p["opacity"] * (blend(p["mode"], GRID, colour) - GRID)
            out[rows, cols, c] = np.interp(y[..., c], np.maximum.accumulate(curve), GRID)
    return np.clip(out, 0, 1)


def kinds_map(steps: list[dict], shape) -> np.ndarray:
    """(H, W) index into KINDS: which block covers each pixel (gray wins: it is lost)."""
    out = np.zeros(shape[:2], dtype=int)
    for step in steps:
        box = step["params"].get("box")
        if box is None or step["filter"] in ("grain", "jpeg"):
            continue
        rows, cols = box_slices(box, shape)
        if step["filter"] == "grayscale_region":
            out[rows, cols] = KINDS.index("gray")
        elif step["filter"] == "color_blend":
            out[rows, cols] = KINDS.index("color")
        elif out[rows, cols].max() != KINDS.index("gray"):
            out[rows, cols] = KINDS.index(step["params"]["mode"])
    return out


def true_lines(steps: list[dict], shape) -> list[dict]:
    height, width = shape[:2]
    found = set()
    for step in steps:
        box = step["params"].get("box")
        if box is None or step["filter"] in ("grain", "jpeg"):
            continue
        rows, cols = box_slices(box, shape)
        for x in (cols.start, cols.stop):
            if 0 < x < width:
                found.add(("v", x, rows.start, rows.stop))
        for y in (rows.start, rows.stop):
            if 0 < y < height:
                found.add(("h", y, cols.start, cols.stop))
    return [{"axis": a, "pos": p, "start": s, "stop": e} for a, p, s, e in sorted(found)]


def edges_found(lines: list[dict], truth: list[dict]) -> tuple[int, int]:
    """(length of the true edges lying on a line found within 2 px, total length)."""
    hit = total = 0
    for side in truth:
        covered = np.zeros(side["stop"] - side["start"], dtype=bool)
        for line in lines:
            if line["axis"] == side["axis"] and abs(line["pos"] - side["pos"]) <= 2:
                lo = max(line["start"], side["start"]) - side["start"]
                hi = min(line["stop"], side["stop"]) - side["start"]
                if hi > lo:
                    covered[lo:hi] = True
        hit += int(covered.sum())
        total += len(covered)
    return hit, total


def restore(img: np.ndarray, detection: Detection | None, untouched=None, guess=False):
    report = FilterReport.empty(img.shape)
    if detection is not None:
        report = report.with_detection(detection)
    return blend_invert.apply(img, report, untouched=untouched, guess=guess)


@dataclass
class Row:
    index: int
    frame: str
    seconds: float
    edges: tuple[int, int]
    told: bool  # the crop has an untouched part to point at
    scores: dict = field(default_factory=dict)  # version -> kind -> (dE mean, PSNR, pixels)
    modes: list = field(default_factory=list)  # (true kind, fitted mode)


def score(clean, img, kinds, kept) -> dict:
    out = {}
    for k, kind in enumerate(KINDS):
        mask = kept & (kinds == k)
        if mask.sum() < 200:
            continue
        out[kind] = (delta_e(clean, img, mask).mean, psnr(clean, img, mask), int(mask.sum()))
    out["all kept"] = (delta_e(clean, img, kept).mean, psnr(clean, img, kept), int(kept.sum()))
    return out


def run_sample(sample) -> tuple[Row, dict]:
    kinds = kinds_map(sample.steps, sample.clean.shape)
    kept = ~sample.lost_mask
    point = untouched_point(sample)  # the same point bench's pipeline-told gets
    started = time.perf_counter()
    found = regions.detect(sample.filtered)
    told, report = restore(sample.filtered, found, untouched=point)
    seconds = time.perf_counter() - started
    guessed, _ = restore(sample.filtered, found, guess=True)
    truth = true_lines(sample.steps, sample.filtered.shape)
    exact = Detection("color_blocks", {"lines": truth, "regions": []}, 1.0)
    told_exact, _ = restore(sample.filtered, exact, untouched=point)
    lines = [] if found is None or not found.confident else found.params["lines"]
    row = Row(sample.index, sample.source, seconds, edges_found(lines, truth), point is not None)
    pictures = {
        "input": sample.filtered,
        "guessing": guessed,
        "told": told,
        "told, true edges": told_exact,
        "oracle": oracle(sample.filtered, sample.steps),
    }
    for version, picture in pictures.items():
        row.scores[version] = score(sample.clean, picture, kinds, kept)
    fits = report.find("block_fits")
    if fits is not None:
        cut = regions.labels(sample.filtered.shape, found.params["lines"])
        for entry in fits.params["regions"]:
            inside = kinds[cut == entry["id"]]
            row.modes.append((KINDS[int(np.bincount(inside).argmax())], entry["mode"]))
    return row, {"lines": lines, "report": report, **pictures}


def sheet_row(row: Row, sample, extra, prefix: str = "") -> tuple[str, list]:
    def draw(img, lines):
        out = img.copy()
        for line in lines:
            a, b, p = line["start"], line["stop"], line["pos"]
            if line["axis"] == "v":
                out[a:b, max(p - 1, 0) : p + 1] = (1, 0, 1)
            else:
                out[max(p - 1, 0) : p + 1, a:b] = (1, 0, 1)
        return out

    before = row.scores["input"]["all kept"]
    after = row.scores["told"]["all kept"]
    title = (
        f"{prefix}#{row.index} {row.frame}  told: kept dE {before[0]:.1f} -> {after[0]:.1f}, "
        f"PSNR {before[1]:.1f} -> {after[1]:.1f} dB"
    )
    return title, [
        ("clean", sample.clean),
        ("eva_blocks (+ edges found)", draw(sample.filtered, extra["lines"])),
        ("guessing", extra["guessing"]),
        ("told the untouched part", extra["told"]),
        ("oracle", extra["oracle"]),
        ("lost (red)", overlay_mask(extra["told"], extra["report"].lost_info_mask)),
    ]


def false_alarms(files: list[Path], seed: int, n: int) -> dict:
    """Clean crops + frames: how many the default changes / marks lost, and guessing changes."""
    rng = np.random.default_rng([seed, 77])
    out = {"changed": 0, "marked": 0, "guessed": 0, "damage": []}
    for index in range(n + FULL_FRAMES):
        frame = load_image(files[int(rng.integers(len(files)))])
        clean = frame if index >= n else random_square(frame, rng, 256, 512)
        found = regions.detect(clean)
        default, report = restore(clean, found)
        out["changed"] += bool(np.abs(default - clean).max() > 1e-6)
        out["marked"] += bool(report.lost_info_mask.any())
        guessed, _ = restore(clean, found, guess=True)
        if np.abs(guessed - clean).max() > 1e-6:
            out["guessed"] += 1
            out["damage"].append(psnr(clean, guessed))
    return out


def table(rows: list[Row]) -> list[str]:
    lines = [
        "| region | pixels | " + " | ".join(f"{v}: dE00 / PSNR" for v in VERSIONS) + " |",
        "|---|---|" + "---|" * len(VERSIONS),
    ]
    for kind in (*KINDS, "all kept"):
        cells, pixels = [], 0
        for version in VERSIONS:
            values = [r.scores[version][kind] for r in rows if kind in r.scores[version]]
            if not values:
                cells.append("-")
                continue
            weights = np.array([v[2] for v in values], dtype=float)
            de = np.average([v[0] for v in values], weights=weights)
            median_psnr = np.median([min(v[1], 60) for v in values])
            cells.append(f"{de:.2f} / {median_psnr:.1f}")
            pixels = int(weights.sum())
        if any(c != "-" for c in cells):
            label = f"**{kind}**" if kind == "all kept" else kind
            lines.append(f"| {label} | {pixels:,} | " + " | ".join(cells) + " |")
    return lines


def change(row: Row, version: str) -> float:
    return row.scores[version]["all kept"][0] - row.scores["input"]["all kept"][0]


def counts(rows: list[Row], version: str) -> str:
    better = sum(change(r, version) < -0.5 for r in rows)
    worse = sum(change(r, version) > 0.5 for r in rows)
    return (
        f"better by > 0.5 dE {better}, worse {worse}, about the same {len(rows) - better - worse}"
    )


def main() -> int:
    make_output_safe()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clean-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--keep", type=int, default=4)
    args = parser.parse_args()

    files = sorted(p for p in args.clean_dir.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        print(f"no images in {args.clean_dir}")
        return 1
    run_dir = Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_blocks"
    rows, sheet, samples = [], [], {}
    for sample in make_samples(args.clean_dir, args.n, seed=args.seed, presets=["eva_blocks"]):
        if (~sample.lost_mask).sum() < 500:
            continue
        row, extra = run_sample(sample)
        rows.append(row)
        samples[row.index] = sample
        if len(sheet) < args.keep:
            sheet.append(sheet_row(row, sample, extra))
        if len(rows) % 20 == 0:
            print(f"  {len(rows)} samples", flush=True)
    for row in sorted(rows, key=lambda r: change(r, "told"), reverse=True)[:2]:
        again, extra = run_sample(samples[row.index])
        sheet.append(sheet_row(again, samples[row.index], extra, "WORST "))

    hit = sum(r.edges[0] for r in rows)
    total = sum(r.edges[1] for r in rows)
    confusion = defaultdict(Counter)
    for row in rows:
        for kind, mode in row.modes:
            confusion[kind][mode] += 1
    alarms = false_alarms(files, args.seed, args.n)
    big = random_square(load_image(files[0]), np.random.default_rng(1), 1024, 1024)
    started = time.perf_counter()
    restore(big, regions.detect(big), untouched=(8, 8))
    big_seconds = time.perf_counter() - started
    with_point = [r for r in rows if r.told]
    pictures = args.n + FULL_FRAMES
    damage = ", ".join(f"{d:.1f}" for d in sorted(alarms["damage"]))
    lines = [
        "# Colour blocks on real frames",
        "",
        f"- frames: {len(files)} in {args.clean_dir}; {len(rows)} eva_blocks crops 256-512 px "
        f"(of {args.n}; the rest left < 500 recoverable px); seed {args.seed}",
        "- scored: the kept pixels (what the filters left recoverable); dE00 pixel-weighted "
        "mean, PSNR median over crops. input = the stage's default (no colour changed "
        "unless told which part is untouched, or given a reference)",
        f"- crops with an untouched part to point at: {len(with_point)} of {len(rows)} "
        "(the others stay as they are when told nothing)",
        "",
        *table(rows),
        "",
        f"- told the untouched part: {counts(rows, 'told')}",
        f"- guessing it: {counts(rows, 'guessing')}",
        f"- block edges found: {hit / max(total, 1):.1%} of their length (within 2 px)",
        "",
        "## Modes fitted when told (region's main true kind -> fitted)",
        *[
            f"- {kind}: " + ", ".join(f"{m} {c}" for m, c in confusion[kind].most_common())
            for kind in KINDS
            if kind in confusion
        ],
        "",
        f"## Clean pictures ({args.n} crops + {FULL_FRAMES} whole frames)",
        f"- default: changed {alarms['changed']}/{pictures}; a region marked lost (gray) in "
        f"{alarms['marked']}/{pictures}",
        f"- guessing: changed {alarms['guessed']}/{pictures}"
        + (f"; PSNR vs untouched {damage} dB" if damage else ""),
        "",
        "## Time",
        f"- crop: median {np.median([r.seconds for r in rows]):.2f} s, max "
        f"{max(r.seconds for r in rows):.2f} s; 1024 x 1024 picture: {big_seconds:.2f} s",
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
