"""Contact sheet of every synthetic filter, to judge them by eye.

    uv run python scripts/synth_sheet.py [image ...] [--seeds 3] [--height 405]

Per filter one row: original | the filter with 3 random settings | a 1:1 crop of the first
(thumbnails hide fine dots and lines) | the 3 results with lost pixels tinted red.
With no images: the synthetic test picture plus everything in data/clean/.
Writes runs/<ts>_synth_sheet/<image>.png
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from unfilter.io import load_image, save_png, to_uint8
from unfilter.synth.filters import FILTERS
from unfilter.synth.samples import clean_test_image
from unfilter.viz import contact_sheet, overlay_mask

CROP = 200  # px, shown at 1:1


def resize_to_height(img: np.ndarray, height: int) -> np.ndarray:
    if img.shape[0] == height:
        return img
    width = round(img.shape[1] * height / img.shape[0])
    im = Image.fromarray(to_uint8(img)).resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def short(params: dict) -> str:
    """Compact one-line summary of a params dict for a cell label."""
    parts = []
    for key, value in params.items():
        if key == "noise_seed":
            continue
        if isinstance(value, float):
            value = f"{value:.2g}"
        elif isinstance(value, list):
            value = "box" if key == "box" else "(" + ",".join(f"{v:.2g}" for v in value) + ")"
        parts.append(f"{key[:5]}={value}")
    return " ".join(parts)


def center_crop(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    y, x = max(0, (h - size) // 2), max(0, (w - size) // 2)
    return img[y : y + size, x : x + size]


def sheet_for(img: np.ndarray, seeds: int) -> np.ndarray:
    rows = []
    for name, module in FILTERS.items():
        results = [module.apply(img, np.random.default_rng(seed)) for seed in range(seeds)]
        cells = [("original", img)]
        cells += [(short(r.params), r.img) for r in results]
        cells.append(("1:1 crop of #1", center_crop(results[0].img, CROP)))
        cells += [
            (f"lost {r.lost_mask.mean():.0%}", overlay_mask(r.img, r.lost_mask)) for r in results
        ]
        rows.append((f"{name}  (LOSSY={module.LOSSY})", cells))
    return contact_sheet(rows, cell_height=CROP)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="*", type=Path)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--height", type=int, default=405, help="work size, like a Pinterest edit")
    args = parser.parse_args()

    sources = [(p.stem, load_image(p)) for p in args.images]
    if not sources:
        sources = [("synthetic", clean_test_image(405, 720))]
        sources += [(p.stem, load_image(p)) for p in sorted(Path("data/clean").glob("*.png"))]
    out_dir = Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_synth_sheet"
    for name, img in sources:
        path = out_dir / f"{name}.png"
        save_png(sheet_for(resize_to_height(img, args.height), args.seeds), path)
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
