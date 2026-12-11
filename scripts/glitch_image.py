"""Run channel alignment + glitch-bar detection / undo on one real image and show the bands.

    uv run python scripts/glitch_image.py data/real/1000107872.jpg [--no-align] [--probe-tiles 160]

Writes runs/<ts>_glitch_<name>/: 00_input.png, 01_align.png, 02_bands.png (the bands found
over the aligned picture: tinted by channel, faint and dashed below CONFIDENT), 03_glitch.png,
lost.png, report.json and sheet.png (whole picture and a 1:1 zoom on the strongest band).

--probe-tiles N (diagnostic, not part of the stage): the same search in vertical strips N px
wide (half overlapping), boxing the confident hits, for glitches over part of a row only.
On sample 1 (2026-10-26) it found none of the visible fragments: at 160 px three boxes, on
the necklace curve and the cross; at 96 px hundreds (shifts near the strip's own width).
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from unfilter.cli import make_output_safe
from unfilter.detect import channel_shift, glitch_rows
from unfilter.inverse import align, glitch
from unfilter.io import load_image, save_png
from unfilter.report import CONFIDENT, FilterReport
from unfilter.viz import BAND_COLOURS, bands_overlay, contact_sheet, overlay_mask

ZOOM = 256  # px, the 1:1 detail crop


def probe_tiles(img: np.ndarray, tile: int) -> tuple[np.ndarray, int, int]:
    """(picture with the confident local hits boxed, confident, all) over strips of `tile` px."""
    width = img.shape[1]
    found = []
    for left in range(0, max(width - tile, 0) + 1, max(tile // 2, 1)):
        detection = glitch_rows.detect(img[:, left : left + tile])
        for band in [] if detection is None else detection.params["bands"]:
            found.append(band | {"left": left, "right": left + tile})
    sure = [b for b in found if b["confidence"] >= CONFIDENT]
    out = img.copy()
    for band in sure:
        rows, cols = slice(band["top"], band["bottom"]), slice(band["left"], band["right"])
        colour = np.asarray(BAND_COLOURS[band["channel"]], dtype=np.float32) / 255
        out[rows, cols] = 0.5 * out[rows, cols] + 0.5 * colour
    return out, len(sure), len(found)


def main() -> int:
    make_output_safe()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path)
    parser.add_argument("--no-align", action="store_true", help="skip channel alignment")
    parser.add_argument("--probe-tiles", type=int, default=0, help="strip width (diagnostic)")
    args = parser.parse_args()

    original = load_image(args.image)
    run_dir = Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_glitch_{args.image.stem}"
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

    found = glitch_rows.detect(aligned)
    if found is not None:
        report = report.with_detection(found)
    restored, report = glitch.apply(aligned, report)
    seconds = time.perf_counter() - started
    bands = [] if found is None else found.params["bands"]
    overlay = bands_overlay(aligned, bands)
    save_png(overlay, run_dir / "02_bands.png")
    save_png(restored, run_dir / "03_glitch.png")
    save_png(report.lost_info_mask.astype(np.float32)[..., None].repeat(3, 2), run_dir / "lost.png")

    height, width = aligned.shape[:2]
    if bands:
        strongest = max(bands, key=lambda b: (b["confidence"], abs(b["shift"])))
        middle = (strongest["top"] + strongest["bottom"]) // 2
    else:
        middle = height // 2
    size = min(ZOOM, height, width)
    top = int(np.clip(middle - size // 2, 0, height - size))
    rows, cols = slice(top, top + size), slice(0, size)
    confident = sum(b["confidence"] >= 0.5 for b in bands)
    sheet = [
        (
            f"{args.image.name}  {len(bands)} band(s) found, {confident} confident  "
            f"({seconds:.1f} s)",
            [
                ("input", original),
                ("aligned", aligned),
                ("bands found", overlay),
                ("glitch undone", restored),
                ("lost (red)", overlay_mask(restored, report.lost_info_mask)),
            ],
        ),
        (
            f"1:1 zoom (rows {rows.start}-{rows.stop}, left edge)",
            [
                ("aligned", aligned[rows, cols]),
                ("bands", overlay[rows, cols]),
                ("undone", restored[rows, cols]),
            ],
        ),
    ]
    if args.probe_tiles:
        boxes = probe_tiles(aligned, args.probe_tiles)
        save_png(boxes[0], run_dir / f"probe_tiles_{args.probe_tiles}.png")
        sheet.append(
            (
                f"tile probe, {args.probe_tiles} px strips (diagnostic, not used): "
                f"{boxes[1]} confident of {boxes[2]} local bands",
                [("boxes", boxes[0])],
            )
        )
    save_png(contact_sheet(sheet, cell_height=420), run_dir / "sheet.png")

    summary = report.to_dict()
    summary["seconds"] = round(seconds, 2)
    (run_dir / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
