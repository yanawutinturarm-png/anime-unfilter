"""How close does a fill workflow come to the truth? Holes cut in clean frames: what the workflow
paints is compared with what was there. scripts/fill_bench.py runs it.

Two numbers and a look. PSNR inside the hole, which prefers a blur to a drawn detail that is a
little off. metrics.patch_distance around it, which does not (None on a PC without DINOv2). And
one sheet per frame and shape, because neither number sees a seam or a face that is the wrong
person. Every hole goes through generative/fill as `restore --mask` would send it.

The gray shape asks something else, so it is not run unless named: the block's pixels keep their
lightness and lose only their colour, as under sample 2's gray block. There, the number to read is
the colour difference to the truth (CIEDE2000, delta_e).
"""

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.color import lab2rgb, rgb2lab

from unfilter import metrics
from unfilter.generative import fill
from unfilter.generative.comfy_client import ComfyClient
from unfilter.io import load_image, to_uint8
from unfilter.report import Detection, FilterReport

SHAPES = ("band", "text", "block", "wide", "thick", "letters")
COLOUR = "gray"  # the block with only its colour lost: run when named (--shapes gray)
SPOILT = (1.0, 0.9, 0.1)  # yellow over the holes: it shows if a model is shown them
MARGIN = 60  # px around a hole's box: what the distance and the sheet look at
SUBTITLE = "I'll keep running until the very end, no matter what"


@dataclass(frozen=True)
class Row:
    frame: str
    shape: str
    seed: int
    psnr: float
    distance: float | None
    delta_e: float  # CIEDE2000 inside the hole, the number to read on the gray shape
    crops: int
    seconds: float
    outside: int  # pixels changed outside the hole and its rim: must be 0


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:  # a PC without it
        return ImageFont.load_default(size)


def holes(height: int, width: int) -> dict[str, np.ndarray]:
    """band: a subtitle bar. text: a subtitle's letters. block: a solid sticker. wide, thick: title
    bands. gray: the block again, for a picture that lost only its colour there. All sizes are for
    1920 x 1080 frames; block, wide and thick cover the frame's middle."""
    masks = {
        name: np.zeros((height, width), dtype=bool) for name in ("band", "block", "wide", "thick")
    }
    y = int(height * 0.84)
    masks["band"][y : y + 64, (width - 1100) // 2 : (width + 1100) // 2] = True
    masks["block"][height // 2 - 170 : height // 2 + 170, width // 2 - 230 : width // 2 + 230] = (
        True
    )
    masks["wide"][
        height // 2 - 75 : height // 2 + 75, (width - 1500) // 2 : (width + 1500) // 2
    ] = True
    masks["thick"][
        height // 2 - 110 : height // 2 + 110, (width - 1000) // 2 : (width + 1000) // 2
    ] = True
    words = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(words)
    draw.text(
        ((width - draw.textlength(SUBTITLE, font=_font(58))) / 2, y), SUBTITLE, 255, _font(58)
    )
    masks["text"] = ndimage.distance_transform_edt(np.asarray(words) < 128) <= 4  # the outline too
    masks[COLOUR] = masks["block"]
    return masks


def _square(frame: np.ndarray, side: int) -> np.ndarray:
    """The middle of the frame as a square of that side (the size of a picture from Pinterest)."""
    height, width = frame.shape[:2]
    short = min(height, width)
    top, left = (height - short) // 2, (width - short) // 2
    middle = frame[top : top + short, left : left + short]
    return cv2.resize(middle, (side, side), interpolation=cv2.INTER_AREA)


def _box(lost: np.ndarray) -> tuple[slice, slice]:
    """The hole's box plus MARGIN, inside the picture."""
    rows, cols = np.flatnonzero(lost.any(axis=1)), np.flatnonzero(lost.any(axis=0))
    return (
        slice(max(rows[0] - MARGIN, 0), min(rows[-1] + MARGIN, lost.shape[0])),
        slice(max(cols[0] - MARGIN, 0), min(cols[-1] + MARGIN, lost.shape[1])),
    )


def _greyed(truth: np.ndarray, lost: np.ndarray) -> np.ndarray:
    """truth with no colour left in the hole: CIELAB a = b = 0, the lightness kept."""
    lab = rgb2lab(truth)
    lab[..., 1:] = 0
    gray = np.clip(lab2rgb(lab), 0, 1).astype(np.float32)
    return np.where(lost[..., None], gray, truth)


def _painted(
    truth, lost, options, colourless: bool = False
) -> tuple[np.ndarray, np.ndarray, FilterReport, float]:
    """(what was sent, what came back, its report, seconds). A run ComfyUI did not finish raises:
    the spoilt picture must not be scored as a result. colourless: the hole lost only its colour."""
    report = FilterReport.empty(truth.shape).with_lost(lost)
    report = report.with_detection(Detection("marked", {}, 1.0, mask=lost))  # at any size
    if colourless:
        spoilt = _greyed(truth, lost)
        report = report.with_detection(Detection("chroma_lost", {}, 1.0, mask=lost))
    else:
        spoilt = np.where(lost[..., None], np.array(SPOILT, dtype=np.float32), truth)
    started = time.perf_counter()
    out, report = fill.apply(spoilt, report, options)
    seconds = time.perf_counter() - started
    failed = [n for n in report.notes if "nothing repainted" in n or "stopped after" in n]
    if failed:
        raise RuntimeError("; ".join(failed))
    return spoilt, out, report, seconds


def _sheet(path: Path, truth: np.ndarray, results: dict[str, np.ndarray], box) -> None:
    tiles = [("truth", truth[box]), *((name, img[box]) for name, img in results.items())]
    height, width = tiles[0][1].shape[:2]
    across = 1 if width > 700 else 2  # a band reads best stacked
    down = math.ceil(len(tiles) / across)
    label = 28
    sheet = Image.new("RGB", (across * width, down * (height + label)), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (name, tile) in enumerate(tiles):
        x, y = (i % across) * width, (i // across) * (height + label)
        draw.text((x + 6, y + 3), name, fill=(240, 220, 120), font=_font(20))
        sheet.paste(Image.fromarray(to_uint8(tile)), (x, y + label))
    sheet.save(path)


def report_markdown(rows: list[Row], name: str, skipped: list[str]) -> str:
    """Means per shape, over the frames and seeds."""
    frames = sorted({r.frame for r in rows})
    seeds = sorted({r.seed for r in rows})
    lines = [
        f"# Fill bench: {name}",
        "",
        f"Frames: {', '.join(frames)}. Seeds: {', '.join(map(str, seeds))}.",
        "dB: PSNR inside the hole, higher is nearer the truth (prefers a blur).",
        "Distance: DINOv2 patches around the hole, 0 = the same (see the sheets too).",
        "",
        "| shape | dB | distance | delta E | crops | s |",
        "|---|---|---|---|---|---|",
    ]
    for shape in (*SHAPES, COLOUR):
        mine = [r for r in rows if r.shape == shape]
        if mine:
            near = [r.distance for r in mine if r.distance is not None]
            distance = f"{np.mean(near):.3f}" if near else "-"
            psnr, crops = np.mean([r.psnr for r in mine]), np.mean([r.crops for r in mine])
            colour, seconds = np.mean([r.delta_e for r in mine]), np.mean([r.seconds for r in mine])
            cells = (
                shape,
                f"{psnr:.2f}",
                distance,
                f"{colour:.2f}",
                f"{crops:.1f}",
                f"{seconds:.1f}",
            )
            lines.append(f"| {' | '.join(cells)} |")
    lines += ["", *skipped] if skipped else []
    changed = sum(r.outside for r in rows)
    lines += ["", f"Pixels changed outside the holes and their rims: {changed}."]
    return "\n".join(lines) + "\n"


def run(
    frames: list[Path],
    workflow: dict,
    name: str,
    client: ComfyClient,
    out_dir: Path,
    seeds: tuple[int, ...] = (0,),
    shapes: tuple[str, ...] = SHAPES,
    letters: Path | None = None,
    prompt: str | None = None,
) -> list[Row]:
    """Every frame, shape and seed. Writes report.md, table.json and one sheet per frame and shape
    to out_dir. letters: a mask (white = hole) laid on a square of each frame, sample 3's letters
    by default in scripts/fill_bench.py; without one that shape is skipped."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mask = None if letters is None else np.asarray(Image.open(letters).convert("L")) > 127
    skipped = ["letters: skipped, no mask given"] if mask is None and "letters" in shapes else []
    rows = []
    for frame in frames:
        full = load_image(frame)
        cut = holes(*full.shape[:2])
        for shape in shapes:
            if shape == "letters" and mask is None:
                continue
            truth = _square(full, mask.shape[0]) if shape == "letters" else full
            lost = mask if shape == "letters" else cut[shape]
            box = _box(lost)
            results = {}
            for seed in seeds:
                options = fill.FillOptions(workflow, name, prompt, seed, client)
                spoilt, out, report, seconds = _painted(truth, lost, options, shape == COLOUR)
                rim = ndimage.distance_transform_edt(~lost) < fill.FEATHER + 1
                psnr = metrics.psnr(out, truth, lost)
                distance = metrics.patch_distance(out[box], truth[box], lost[box])
                rows.append(
                    Row(
                        frame.stem,
                        shape,
                        seed,
                        round(psnr, 2),
                        None if distance is None else round(distance, 3),
                        round(metrics.delta_e(out, truth, lost).mean, 2),
                        len(report.find("ai_generated").params["regions"]),
                        round(seconds, 2),
                        int((out != spoilt).any(axis=2)[~rim].sum()),
                    )
                )
                results[f"{name}, seed {seed}"] = out
            _sheet(out_dir / f"{frame.stem}_{shape}.png", truth, results, box)
    table = json.dumps([asdict(row) for row in rows], indent=1)
    (out_dir / "table.json").write_text(table, encoding="utf-8")
    (out_dir / "report.md").write_text(report_markdown(rows, name, skipped), encoding="utf-8")
    return rows
