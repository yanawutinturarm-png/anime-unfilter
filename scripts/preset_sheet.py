"""Each preset next to the real sample it imitates, plus simple numbers to compare them.

    uv run python scripts/preset_sheet.py [--clean data/clean/edgerunners_ep06_23m56s.png]

Row per preset: real sample | preset on the clean frame (3 seeds) | lost pixels (red, seed 0).
The clean frame is centre-cropped square like the Pinterest edits. Writes
runs/<ts>_preset_sheet/sheet.png and compare.md.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from unfilter.io import load_image, save_png, to_uint8
from unfilter.synth.color import lum, rgb_to_hsv
from unfilter.synth.presets import PRESETS
from unfilter.viz import contact_sheet, overlay_mask

SAMPLES = {
    "eva_blocks": "data/real/1000107873.jpg",
    "cyber_glitch": "data/real/1000107872.jpg",
    "neon_halftone": "data/real/1000107874.jpg",
}
SIZE = 736  # the samples are ~736 px wide (Pinterest)


def square(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    h, w = img.shape[:2]
    side = min(h, w)
    y, x = (h - side) // 2, (w - side) // 2
    im = Image.fromarray(to_uint8(img[y : y + side, x : x + side]))
    return np.asarray(im.resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255


def stats(img: np.ndarray) -> dict[str, float]:
    """A few numbers that describe a 'look' independent of the content."""
    hsv, y = rgb_to_hsv(img), lum(img)
    chroma = img.max(-1) - img.min(-1)
    mid = (y > 0.15) & (y < 0.85)
    quant = (to_uint8(img) >> 4).reshape(-1, 3)  # 16 levels per channel
    _, counts = np.unique(quant, axis=0, return_counts=True)
    counts = np.sort(counts)[::-1]
    palette = int(np.searchsorted(np.cumsum(counts), 0.9 * counts.sum()) + 1)
    # Periodic patterns (dots, scanlines) = isolated spikes in the spectrum away from the centre.
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(y - y.mean())))
    h, w = y.shape
    yy, xx = np.ogrid[:h, :w]
    far = np.hypot(yy - h / 2, xx - w / 2) > 0.08 * min(h, w)
    periodic = float(spectrum[far].max() / (np.median(spectrum[far]) + 1e-9))
    return {
        "saturation": float(hsv[..., 1].mean()),
        "dark share": float((y < 0.1).mean()),
        "gray share": float(((chroma < 0.06) & mid).sum() / max(mid.sum(), 1)),
        "palette (90%)": palette,
        "periodic peak": periodic,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--clean", type=Path, default=Path("data/clean/edgerunners_ep06_23m56s.png")
    )
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    clean = square(load_image(args.clean))
    out_dir = Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_preset_sheet"
    rows, lines = [], [f"# Presets vs real samples ({datetime.now():%Y-%m-%d %H:%M})", ""]
    for name, preset in PRESETS.items():
        real = square(load_image(SAMPLES[name]))
        results = [preset(clean, np.random.default_rng(seed)) for seed in range(args.seeds)]
        cells = [(f"REAL {Path(SAMPLES[name]).name}", real)]
        cells += [(f"{name} seed {i}", r.img) for i, r in enumerate(results)]
        cells.append(
            (
                f"lost {results[0].lost_mask.mean():.0%}",
                overlay_mask(results[0].img, results[0].lost_mask),
            )
        )
        rows.append((name, cells))

        real_stats = stats(real)
        synth_stats = [stats(r.img) for r in results]
        lines += [
            f"## {name}",
            "",
            "| measure | real | preset (min..max of seeds) |",
            "|---|---|---|",
        ]
        for key, value in real_stats.items():
            values = [s[key] for s in synth_stats]
            lines.append(f"| {key} | {value:.3g} | {min(values):.3g} .. {max(values):.3g} |")
        lines.append("")
    save_png(contact_sheet(rows, cell_height=300), out_dir / "sheet.png")
    report = "\n".join(lines)
    (out_dir / "compare.md").write_text(report + "\n", encoding="utf-8")
    print(report)
    print(out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
