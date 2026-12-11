"""text_overlay: big text painted over the picture ("KEEP RUNNING" in sample 3).

Rendered with a bold system font (Impact / Arial Black on Windows, Pillow's own font if
missing), optionally tilted. Where the paint is (nearly) opaque the picture underneath is
gone: lost_mask, for inpainting later. This is a synthetic edit we add ourselves; it is not
for removing anyone's watermark or signature (CLAUDE.md).
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from unfilter.synth.base import MIN_GAIN, FilterResult, finish

LOSSY = True
WORDS = ("KEEP\nRUNNING", "NIGHT CITY", "EDGERUNNER", "NO FUTURE", "STAY\nALIVE", "DREAM", "RUN")
FONT_FILES = {"impact": "impact.ttf", "arialblack": "ariblk.ttf"}


def sample_params(rng: np.random.Generator) -> dict:
    return {
        "text": str(rng.choice(WORDS)),
        "font": str(rng.choice(list(FONT_FILES))),
        "size": round(float(rng.uniform(0.12, 0.3)), 3),  # line height, fraction of image height
        "center": [round(float(v), 3) for v in rng.uniform(0.3, 0.7, 2)],  # x, y fractions
        "angle": round(float(rng.uniform(-12, 12)), 1),  # degrees, counter-clockwise
        "color": [round(float(c), 3) for c in rng.uniform(0, 1, 3)],
        "opacity": round(float(rng.uniform(0.85, 1.0)), 3),
    }


def _font(name: str, px: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT_FILES.get(name, name), px)
    except OSError:  # font not installed on this machine: Pillow's built-in one
        return ImageFont.load_default(size=px)


def text_mask(shape: tuple[int, int], params: dict) -> np.ndarray:
    """0..1 coverage of the text, anti-aliased."""
    height, width = shape
    cx, cy = params["center"][0] * width, params["center"][1] * height
    canvas = Image.new("L", (width, height), 0)
    font = _font(params["font"], max(8, round(params["size"] * height)))
    ImageDraw.Draw(canvas).multiline_text(
        (cx, cy), params["text"], font=font, fill=255, anchor="mm", align="center", spacing=0
    )
    if params["angle"]:
        canvas = canvas.rotate(params["angle"], resample=Image.Resampling.BILINEAR, center=(cx, cy))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    paint = params["opacity"] * text_mask(img.shape[:2], params)[..., None]
    color = np.asarray(params["color"], dtype=np.float32)
    out = img * (1 - paint) + color * paint
    lost = (1 - paint[..., 0]) < MIN_GAIN  # the original weighs (1 - paint) underneath
    return FilterResult(finish(out), params, lost)
