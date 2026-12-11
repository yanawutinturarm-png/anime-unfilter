"""Evaluate the denoise stage (detect.noise + inverse.denoise) on real clean frames.

    uv run python scripts/eval_denoise.py [--n 60] [--seed 0] [--keep 4]

Each sample is a random 256-512 px crop of a data/clean/ frame with synth.grain (random sigma
2.6-15/255, mono or colour); every second one is also re-saved as JPEG (quality 60-85) like
the eva preset. Clean crops and whole frames count false alarms, and the same crops saved as
JPEG (quality 60-95, no grain) show what the stage does to a clean upload. The stage uses
SCUNet when it can run here (spandrel + CUDA + weights), else non-local means. Writes
runs/<ts>_denoise/report.md and sheet.png (clean | noisy | denoised | diff x4 | 1:1 zoom on
line art), the first --keep samples plus the 2 worst.
"""

import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage

from unfilter.cli import make_output_safe
from unfilter.detect import noise
from unfilter.evaluate import IMAGE_SUFFIXES, random_square
from unfilter.inverse import denoise, learned_denoise
from unfilter.io import load_image, save_png
from unfilter.metrics import psnr, ssim
from unfilter.report import FilterReport
from unfilter.synth.color import lum
from unfilter.synth.filters import grain, jpeg
from unfilter.viz import contact_sheet

FULL_FRAMES = 10
ZOOM = 128


@dataclass
class Row:
    index: int
    frame: str
    sigma: float  # true grain sigma, 0..1
    jpeg: int | None  # quality, or None
    estimate: float  # measured sigma (nan when not detected)
    denoised: bool
    psnr_before: float
    psnr_after: float
    ssim_before: float
    ssim_after: float
    lines_kept: float  # line-art contrast after / before (clean), nan without line art
    seconds: float
    method: str  # scunet, nlmeans or - (left alone)


def restore(img: np.ndarray):
    started = time.perf_counter()
    report = FilterReport.empty(img.shape)
    detection = noise.detect(img)
    if detection is not None:
        report = report.with_detection(detection)
    out, report = denoise.apply(img, report)
    return out, report, detection, time.perf_counter() - started


def line_contrast(clean: np.ndarray, img: np.ndarray) -> float:
    """Mean brightness just beside the dark lines minus on them (line art's contrast)."""
    dark = lum(clean) < 0.15
    ring = ndimage.binary_dilation(dark, iterations=2) & ~dark
    if dark.sum() < 50 or ring.sum() < 50:
        return float("nan")
    return float(lum(img)[ring].mean() - lum(img)[dark].mean())


def run_sample(files: list[Path], seed: int, index: int):
    rng = np.random.default_rng([seed, index])
    path = files[int(rng.integers(len(files)))]
    clean = random_square(load_image(path), rng, 256, 512)
    noisy = grain.apply(clean, rng)
    quality = int(rng.integers(60, 86)) if index % 2 else None
    img = noisy.img if quality is None else jpeg.apply(noisy.img, None, quality=quality).img
    return path, clean, noisy.params, quality, img, *restore(img)


def method_used(report: FilterReport) -> str:
    if report.find("learned_denoise") is not None:
        return "scunet"
    return denoise.method() if "denoise" in report.stages else "-"


def score(index, path, clean, params, quality, img, out, report, detection, seconds) -> Row:
    before, after = line_contrast(clean, img), line_contrast(clean, out)
    reference = line_contrast(clean, clean)
    kept = after / reference if np.isfinite(reference) and reference > 0.05 else float("nan")
    del before
    return Row(
        index,
        path.name,
        params["sigma"],
        quality,
        float("nan") if detection is None else detection.params["sigma"],
        "denoise" in report.stages,
        psnr(clean, img),
        psnr(clean, out),
        ssim(clean, img),
        ssim(clean, out),
        kept,
        seconds,
        method_used(report),
    )


def zoom_on_lines(clean: np.ndarray) -> tuple[slice, slice]:
    """The ZOOM x ZOOM window with the most line art."""
    dark = (lum(clean) < 0.15).astype(np.float64)
    size = min(ZOOM, *clean.shape[:2])
    density = ndimage.uniform_filter(dark, size)
    half = size // 2
    inner = density[half : clean.shape[0] - half, half : clean.shape[1] - half]
    y, x = np.unravel_index(np.argmax(inner), inner.shape)
    return slice(y, y + size), slice(x, x + size)


def sheet_row(row: Row, clean, img, out, prefix=""):
    title = (
        f"{prefix}#{row.index} {row.frame}  sigma {row.sigma * 255:.1f}/255"
        + (f" + JPEG q{row.jpeg}" if row.jpeg else "")
        + f"  PSNR {row.psnr_before:.1f} -> {row.psnr_after:.1f} dB"
    )
    rows, cols = zoom_on_lines(clean)
    return title, [
        ("clean", clean),
        ("noisy", img),
        ("denoised", out),
        ("|diff| x4", np.clip(np.abs(clean - out) * 4, 0, 1)),
        ("zoom noisy", img[rows, cols]),
        ("zoom denoised", out[rows, cols]),
    ]


def false_alarms(files: list[Path], seed: int, n: int) -> tuple[int, float, list, list]:
    """On n crops + whole frames: (images denoised, worst PSNR vs the untouched image, sigmas,
    and per crop saved as JPEG q60-95: (denoised?, PSNR change vs clean from the JPEG's))."""
    rng = np.random.default_rng([seed, 77])
    hits, worst, levels, uploads = 0, float("inf"), [], []
    for index in range(n + FULL_FRAMES):
        frame = load_image(files[int(rng.integers(len(files)))])
        clean = frame if index >= n else random_square(frame, rng, 256, 512)
        out, report, detection, _ = restore(clean)
        levels.append(0.0 if detection is None else detection.params["sigma"] * 255)
        if "denoise" in report.stages:
            hits += 1
            worst = min(worst, psnr(clean, out))
        if index < n:
            saved = jpeg.apply(clean, None, quality=int(rng.integers(60, 96))).img
            out, report, _, _ = restore(saved)
            change = psnr(clean, out) - psnr(clean, saved)
            uploads.append(("denoise" in report.stages, change))
    return hits, worst, levels, uploads


def summary(rows: list[Row], label: str) -> list[str]:
    est = [r.estimate / r.sigma for r in rows if np.isfinite(r.estimate)]
    gain = [r.psnr_after - r.psnr_before for r in rows]
    kept = [r.lines_kept for r in rows if np.isfinite(r.lines_kept)]
    return [
        "",
        f"## {label} ({len(rows)} crops)",
        f"- denoised: {sum(r.denoised for r in rows)}/{len(rows)} "
        f"({', '.join(f'{m} {n}' for m, n in sorted(Counter(r.method for r in rows).items()))})",
        f"- sigma measured / true: median {np.median(est):.2f}, p5 {np.percentile(est, 5):.2f}, "
        f"p95 {np.percentile(est, 95):.2f}",
        f"- PSNR: median {np.median([r.psnr_before for r in rows]):.1f} -> "
        f"{np.median([r.psnr_after for r in rows]):.1f} dB; gain median {np.median(gain):+.1f}, "
        f"min {min(gain):+.1f}",
        f"- SSIM: median {np.median([r.ssim_before for r in rows]):.3f} -> "
        f"{np.median([r.ssim_after for r in rows]):.3f}",
        f"- line-art contrast kept: median {np.median(kept):.0%}, min {min(kept):.0%}"
        if kept
        else "- line-art contrast: no line art in these crops",
        f"- time per crop: median {np.median([r.seconds for r in rows]) * 1000:.0f} ms, "
        f"max {max(r.seconds for r in rows) * 1000:.0f} ms",
    ]


def main() -> int:
    make_output_safe()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clean-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--keep", type=int, default=4)
    args = parser.parse_args()

    files = sorted(p for p in args.clean_dir.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        print(f"no images in {args.clean_dir}")
        return 1
    run_dir = Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_denoise"
    rows, sheet = [], []
    for index in range(args.n):
        path, clean, params, quality, img, out, report, detection, seconds = run_sample(
            files, args.seed, index
        )
        row = score(index, path, clean, params, quality, img, out, report, detection, seconds)
        rows.append(row)
        if index < args.keep:
            sheet.append(sheet_row(row, clean, img, out))
        if (index + 1) % 20 == 0:
            print(f"  {index + 1}/{args.n}", flush=True)
    worst = sorted(rows, key=lambda r: r.psnr_after - r.psnr_before)[:2]
    for row in worst:
        if row.index >= args.keep:
            _, clean, _, _, img, out, *_ = run_sample(files, args.seed, row.index)
            sheet.append(sheet_row(row, clean, img, out, prefix="WORST GAIN "))

    hits, worst_fa, levels, uploads = false_alarms(files, args.seed, args.n)
    upload_hits = [change for touched, change in uploads if touched]
    frame = load_image(files[0])
    noisy = grain.apply(frame, None, sigma=0.03, mono=False, noise_seed=1).img
    _, _, _, frame_seconds = restore(noisy)
    total = args.n + FULL_FRAMES
    lines = [
        "# Denoise on real frames",
        "",
        f"- frames: {len(files)} in {args.clean_dir}; {args.n} crops 256-512 px; seed {args.seed}",
        "- filter: synth.grain (sigma 2.6-15/255, mono or colour); odd samples then JPEG q60-85",
        *summary([r for r in rows if r.jpeg is None], "grain"),
        *summary([r for r in rows if r.jpeg is not None], "grain + JPEG"),
        "",
        f"## False alarms ({args.n} clean crops + {FULL_FRAMES} whole frames)",
        f"- denoised although clean: {hits}/{total}"
        + ("" if hits == 0 else f"; worst PSNR vs untouched {worst_fa:.1f} dB"),
        f"- measured noise on clean pictures (/255): median {np.median(levels):.2f}, "
        f"max {max(levels):.2f}",
        f"- the crops saved as JPEG q60-95 (no grain): denoised {len(upload_hits)}/{len(uploads)}"
        + (
            f"; PSNR vs clean changed by median {np.median(upload_hits):+.2f} dB, "
            f"worst {min(upload_hits):+.2f}"
            if upload_hits
            else ""
        ),
        "",
        "## Time",
        f"- one whole {frame.shape[1]}x{frame.shape[0]} frame (detect + denoise, "
        f"{'SCUNet on the GPU' if learned_denoise.why_not() is None else 'NLM on the CPU'}): "
        f"{frame_seconds:.2f} s",
        "",
        "## Worst gains",
        *[
            f"- #{r.index} {r.frame}: sigma {r.sigma * 255:.1f}/255"
            + (f" JPEG q{r.jpeg}" if r.jpeg else "")
            + f", PSNR {r.psnr_before:.1f} -> {r.psnr_after:.1f} dB"
            for r in worst
        ],
    ]
    report = "\n".join(lines) + "\n"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    save_png(contact_sheet(sheet, cell_height=220), run_dir / "sheet.png")
    print(report)
    print(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
