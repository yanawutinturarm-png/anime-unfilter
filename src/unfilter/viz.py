"""Contact sheets: labelled grids of images, for checking results by eye."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from unfilter.io import load_image, to_uint8

LABEL_HEIGHT = 22  # px of text under each cell and above each row
GAP = 6
BACKGROUND = (24, 24, 24)


def overlay_mask(img: np.ndarray, mask: np.ndarray, color=(1.0, 0.0, 0.0), alpha=0.5):
    """Tint the masked pixels with `color` (used to show lost_mask in red)."""
    out = img.astype(np.float32, copy=True)
    out[mask] = (1 - alpha) * out[mask] + alpha * np.asarray(color, dtype=np.float32)
    return out


def _cell(img: np.ndarray, height: int) -> Image.Image:
    width = max(1, round(img.shape[1] * height / img.shape[0]))
    return Image.fromarray(to_uint8(img)).resize((width, height), Image.Resampling.LANCZOS)


def contact_sheet(
    rows: list[tuple[str, list[tuple[str, np.ndarray]]]], cell_height: int = 160
) -> np.ndarray:
    """rows = [(row title, [(cell label, image), ...]), ...] -> one float32 RGB image."""
    font = ImageFont.load_default(size=14)
    rendered = [
        (title, [(label, _cell(img, cell_height)) for label, img in cells]) for title, cells in rows
    ]
    width = max(sum(c.width + GAP for _, c in cells) + GAP for _, cells in rendered)
    row_height = LABEL_HEIGHT + cell_height + LABEL_HEIGHT
    sheet = Image.new("RGB", (width, row_height * len(rendered)), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    for r, (title, cells) in enumerate(rendered):
        top = r * row_height
        draw.text((GAP, top + 3), title, fill=(255, 220, 90), font=font)
        x = GAP
        for label, cell in cells:
            sheet.paste(cell, (x, top + LABEL_HEIGHT))
            draw.text(
                (x, top + LABEL_HEIGHT + cell_height + 3),
                label[: cell.width // 7],
                fill=(220, 220, 220),
                font=font,
            )
            x += cell.width + GAP
    return np.asarray(sheet, dtype=np.float32) / 255.0


DIFF_GAIN = 4  # |restored - clean| x 4, so small errors are visible


def restoration_sheet(samples_dir: str | Path, cell_height: int = 200) -> np.ndarray:
    """One row per saved sample: clean | filtered | restored | diff x4 | lost (red on filtered)."""
    folder = Path(samples_dir)
    rows = []
    for clean_path in sorted(folder.glob("*_clean.png")):
        prefix = clean_path.name.removesuffix("_clean.png")
        clean = load_image(clean_path)
        filtered = load_image(folder / f"{prefix}_filtered.png")
        restored = load_image(folder / f"{prefix}_restored.png")
        lost = load_image(folder / f"{prefix}_lost.png")[..., 0] > 0.5
        diff = np.clip(np.abs(restored - clean).mean(axis=-1) * DIFF_GAIN, 0, 1)
        cells = [
            ("clean", clean),
            ("filtered", filtered),
            ("restored", restored),
            (f"diff x{DIFF_GAIN}", np.repeat(diff[..., None], 3, axis=-1)),
            (f"lost {lost.mean():.0%}", overlay_mask(filtered, lost)),
        ]
        rows.append((prefix, cells))
    return contact_sheet(rows, cell_height=cell_height)


PEAK_COLOURS = {"halftone": (255, 210, 0), "scanlines": (0, 220, 255), "jpeg_grid": (150, 150, 150)}


def spectrum_image(img: np.ndarray, detections=()) -> np.ndarray:
    """Log spectrum of the brightness (zero frequency in the centre), with each detection's
    peaks and their mirrors circled: yellow halftone, cyan scanlines, grey JPEG grid; a thin
    circle when the detection is below CONFIDENT (not acted on)."""
    from unfilter.spectrum import log_spectrum

    gray = img @ np.array([0.299, 0.587, 0.114]) if img.ndim == 3 else img
    magnitude = log_spectrum(gray)
    low, high = np.percentile(magnitude, [1.0, 99.9])
    shade = np.clip((magnitude - low) / max(high - low, 1e-9), 0, 1)
    canvas = Image.fromarray(to_uint8(np.repeat(shade[..., None], 3, axis=2)))
    draw = ImageDraw.Draw(canvas)
    height, width = magnitude.shape
    for detection in detections:
        colour = PEAK_COLOURS.get(detection.type, (255, 80, 80))
        line = 2 if detection.confident else 1
        for fx, fy, *_ in detection.params.get("peaks", []):
            for sx, sy in ((fx, fy), (-fx, -fy)):
                x = width // 2 + sx * width
                y = height // 2 + sy * height
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=colour, width=line)
    return np.asarray(canvas, dtype=np.float32) / 255.0


BAND_COLOURS = {"all": (255, 210, 0), "r": (255, 60, 60), "g": (60, 230, 90), "b": (70, 130, 255)}
STRIP = 12  # px: the side strips of bands_overlay (true bands | found bands)


def bands_overlay(img: np.ndarray, bands: list[dict], truth: list[dict] | None = None):
    """Glitch bands on the picture: each band's rows tinted by channel (all yellow, r red,
    g green, b blue), its top and bottom drawn as lines and its shift written at the left; a
    band below CONFIDENT is tinted faintly with dashed lines (not acted on). Two strips on
    the right show the rows the true bands cover (when given) and the found ones."""
    from unfilter.report import CONFIDENT

    height, width = img.shape[:2]
    canvas = Image.new("RGB", (width + 2 * STRIP, height), BACKGROUND)
    picture = to_uint8(img).astype(np.float32)
    for band in bands:
        colour = np.asarray(BAND_COLOURS[band["channel"]], dtype=np.float32)
        alpha = 0.3 if band["confidence"] >= CONFIDENT else 0.12
        rows = slice(band["top"], band["bottom"])
        picture[rows] = (1 - alpha) * picture[rows] + alpha * colour
    canvas.paste(Image.fromarray(picture.astype(np.uint8)), (0, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=max(10, min(18, height // 40)))
    for band in bands:
        colour = BAND_COLOURS[band["channel"]]
        sure = band["confidence"] >= CONFIDENT
        for y in (band["top"], band["bottom"] - 1):
            for x in range(0, width, 1 if sure else 8):
                draw.line((x, y, min(x + (width if sure else 3), width - 1), y), fill=colour)
        label = f"{band['shift']:+d} px {band['channel']} {band['confidence']:.2f}"
        draw.text((4, band["top"] + 1), label, fill=colour, font=font)
    for column, listed in ((0, truth or []), (1, bands)):
        left = width + column * STRIP
        for band in listed:
            draw.rectangle(
                (left + 1, band["top"], left + STRIP - 2, band["bottom"] - 1),
                fill=BAND_COLOURS[band["channel"]],
            )
    return np.asarray(canvas, dtype=np.float32) / 255.0
