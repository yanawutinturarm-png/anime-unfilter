"""Run channel alignment + FFT descreen on one real image and show what changed.

    uv run python scripts/descreen_image.py data/real/1000107874.jpg [--no-align] [--am-descreen]

Writes runs/<ts>_descreen_<name>/: 00_input.png, 01_align.png, 02_<stages>.png, the spectra
before / after (peaks circled), report.json and sheet.png (whole image, spectra, and a 1:1
zoom where the descreen changed the most).
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage

from unfilter.cli import make_output_safe
from unfilter.detect import channel_shift, fft_peaks
from unfilter.inverse import align, notch
from unfilter.io import load_image, save_png
from unfilter.report import FilterReport
from unfilter.viz import contact_sheet, overlay_mask, spectrum_image

ZOOM = 192  # px, the 1:1 detail crop


def busiest_window(change: np.ndarray, size: int) -> tuple[slice, slice]:
    """The size x size window where the picture changed the most."""
    energy = ndimage.uniform_filter(change, size)
    height, width = change.shape
    half = size // 2
    inner = energy[half : height - half, half : width - half]
    y, x = np.unravel_index(np.argmax(inner), inner.shape)
    return slice(y, y + size), slice(x, x + size)


def main() -> int:
    make_output_safe()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path)
    parser.add_argument("--no-align", action="store_true", help="skip channel alignment")
    parser.add_argument(
        "--am-descreen",
        action="store_true",
        help="also descreen broad colour / AM screens (could be texture in the art itself)",
    )
    args = parser.parse_args()

    original = load_image(args.image)
    run_dir = Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_descreen_{args.image.stem}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_png(original, run_dir / "00_input.png")
    report = FilterReport.empty(original.shape)
    started = time.perf_counter()

    aligned = original
    if not args.no_align:
        shift = channel_shift.detect(original)
        if shift is not None:
            report = report.with_detection(shift)
        aligned, report = align.apply(original, report)
    save_png(aligned, run_dir / "01_align.png")

    patterns = fft_peaks.detect(aligned)
    for detection in patterns:
        report = report.with_detection(detection)
    restored, report = notch.apply(aligned, report, broad_screens=args.am_descreen)
    seconds = time.perf_counter() - started
    done = "_".join(stage for stage in report.stages if stage != "align") or "nothing"
    save_png(restored, run_dir / f"02_{done}.png")

    before = spectrum_image(aligned, patterns)
    after = spectrum_image(restored, patterns)  # same circles: are those peaks gone?
    save_png(before, run_dir / "spectrum_before.png")
    save_png(after, run_dir / "spectrum_after.png")

    change = np.abs(aligned - restored).mean(axis=2)
    rows, cols = busiest_window(change, min(ZOOM, *change.shape))
    diff = np.clip(np.abs(aligned - restored) * 4, 0, 1)
    sheet = [
        (
            f"{args.image.name}  ({seconds:.1f} s)",
            [
                ("input", original),
                ("aligned", aligned),
                ("descreened", restored),
                ("|aligned - descreened| x4", diff),
                ("lost: detail gone (red)", overlay_mask(restored, report.lost_info_mask)),
            ],
        ),
        ("spectrum (brightness), detected peaks circled", [("before", before), ("after", after)]),
        (
            f"1:1 zoom where it changed most (y {rows.start}, x {cols.start})",
            [
                ("aligned", aligned[rows, cols]),
                ("descreened", restored[rows, cols]),
                ("|diff| x4", diff[rows, cols]),
            ],
        ),
    ]
    save_png(contact_sheet(sheet, cell_height=360), run_dir / "sheet.png")

    summary = report.to_dict()
    for entry in summary["detections"]:
        entry["params"] = {k: v for k, v in entry["params"].items() if k != "peaks"}
    summary["seconds"] = round(seconds, 2)
    (run_dir / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
