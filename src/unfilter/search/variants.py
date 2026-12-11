"""Search variants (full, least-filtered crop, grayscale, face crop): heavy filters hurt recall.

trace.moe matches an MPEG-7 ColorLayout: an 8x8 grid of average colors over the whole frame.
A color filter changes that grid, so besides the full image we also try a crop that looks
least filtered, a desaturated copy and a center crop, and keep whichever scores best.
"""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from unfilter.io import to_uint8

VARIANT_NAMES = ("full", "least_filtered", "grayscale", "center")
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)  # Rec. 709 luma weights
CHROMA_EPS = 0.04  # max-min channel spread below this counts as "no color"
MIDTONE = (0.15, 0.85)  # only judge "lost color" on mid-tones: lines/paper are gray anyway
CLIP_LO, CLIP_HI = 0.5 / 255, 254.5 / 255
# Near-black / near-white pixels give trace.moe nothing to match on: a mostly dark crop
# matched unrelated dark frames at 87% in the live check. Such crops are penalised when
# choosing, and crops above MAX_EMPTY are not searched at all (full frames always are).
EMPTY_LUMA = (0.08, 0.95)
MAX_EMPTY = 0.6
CENTER_FRACTION = 0.6  # center crop = middle 60%: stand-in for a face crop

Box = tuple[int, int, int, int]  # (x0, y0, x1, y1) in input pixels, x1/y1 exclusive


@dataclass(frozen=True)
class Variant:
    name: str
    image: np.ndarray  # float32 RGB [0, 1]
    box: Box
    skip: str | None = None  # why this variant should not be searched, if it shouldn't


@dataclass(frozen=True)
class CropScore:
    """How filtered a crop looks. Each term is in [0, 1]; lower is cleaner."""

    box: Box
    gray: float  # share of mid-tone pixels with no color (grayscale / "color" blend)
    tint: float  # how much all hues point one way (tinted block, duotone)
    clipped: float  # share of pixels with SOME channels clipped (oversaturation)
    empty: float  # share of near-black / near-white pixels (nothing to search with)

    @property
    def score(self) -> float:
        return self.gray + self.tint + self.clipped + self.empty


def center_box(width: int, height: int) -> Box:
    margin = (1 - CENTER_FRACTION) / 2
    return (
        round(width * margin),
        round(height * margin),
        round(width * (1 - margin)),
        round(height * (1 - margin)),
    )


def crop(img: np.ndarray, box: Box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


def to_grayscale(img: np.ndarray) -> np.ndarray:
    luma = img @ LUMA
    return np.repeat(luma[..., None], 3, axis=-1).astype(np.float32)


def candidate_boxes(width: int, height: int) -> list[Box]:
    """Nine half-size windows: 3x3 positions (start, middle, end) on each axis."""
    cw, ch = width // 2, height // 2
    xs = [0, (width - cw) // 2, width - cw]
    ys = [0, (height - ch) // 2, height - ch]
    return [(x, y, x + cw, y + ch) for y in ys for x in xs]


def score_crops(img: np.ndarray) -> list[CropScore]:
    luma = img @ LUMA
    chroma = img.max(axis=-1) - img.min(axis=-1)
    midtone = (luma > MIDTONE[0]) & (luma < MIDTONE[1])
    no_color = midtone & (chroma < CHROMA_EPS)

    # Opponent-color vector per pixel: its angle is the hue, its length ~ chroma.
    # For a crop, |sum of vectors| / sum of |vectors| is 1 when every pixel has the same
    # hue (a tint) and near 0 when hues are spread around the color wheel.
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    hue_x = r - (g + b) / 2
    hue_y = (np.sqrt(3) / 2) * (g - b)
    hue_len = np.hypot(hue_x, hue_y)

    # Oversaturation clips single channels; pure white / pure black (all channels) is normal.
    at_limit = (img <= CLIP_LO) | (img >= CLIP_HI)
    partial_clip = at_limit.any(axis=-1) & ~at_limit.all(axis=-1)
    empty = (luma < EMPTY_LUMA[0]) | (luma > EMPTY_LUMA[1])

    scores = []
    for box in candidate_boxes(img.shape[1], img.shape[0]):
        x0, y0, x1, y1 = box
        win = np.s_[y0:y1, x0:x1]
        mids = midtone[win].sum()
        gray = float(no_color[win].sum() / mids) if mids else 0.0
        total_len = hue_len[win].sum()
        tint = 0.0  # a crop with no color at all has no hue to concentrate
        if total_len > 1e-6:
            tint = float(np.hypot(hue_x[win].sum(), hue_y[win].sum()) / total_len)
        clipped = float(partial_clip[win].mean())
        scores.append(CropScore(box, gray, tint, clipped, float(empty[win].mean())))
    return scores


def empty_share(img: np.ndarray) -> float:
    luma = img @ LUMA
    return float(((luma < EMPTY_LUMA[0]) | (luma > EMPTY_LUMA[1])).mean())


def _crop_skip(empty: float) -> str | None:
    if empty <= MAX_EMPTY:
        return None
    return f"crop is {empty:.0%} near-black/white; trace.moe cannot tell such crops apart"


def make_variants(img: np.ndarray) -> tuple[list[Variant], list[CropScore]]:
    """All search variants, in VARIANT_NAMES order, plus the crop scores behind the choice."""
    height, width = img.shape[:2]
    whole = (0, 0, width, height)
    scores = score_crops(img)
    best = min(scores, key=lambda s: s.score)
    middle = center_box(width, height)
    center = crop(img, middle)
    variants = [
        Variant("full", img, whole),
        Variant("least_filtered", crop(img, best.box), best.box, _crop_skip(best.empty)),
        Variant("grayscale", to_grayscale(img), whole),
        Variant("center", center, middle, _crop_skip(empty_share(center))),
    ]
    return variants, scores


def encode_jpeg(img: np.ndarray, max_side: int = 640, quality: int = 90) -> bytes:
    """JPEG bytes for upload. trace.moe recommends ~640x360: bigger does not search better."""
    im = Image.fromarray(to_uint8(img), "RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)  # never enlarges
    buffer = BytesIO()
    im.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def draw_crop_scores(img: np.ndarray, scores: list[CropScore]) -> np.ndarray:
    """Debug overlay: every candidate window with its score; the chosen one in green."""
    best = min(scores, key=lambda s: s.score)
    im = Image.fromarray(to_uint8(img), "RGB")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=max(12, img.shape[0] // 40))
    for s in sorted(scores, key=lambda s: s is best):  # draw the winner last, on top
        color, width = ((0, 255, 0), 4) if s is best else ((255, 255, 255), 1)
        x0, y0, x1, y1 = s.box
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=color, width=width)
        # Two short lines, so labels of overlapping windows don't run into each other.
        label = f"{s.score:.2f}\ng{s.gray:.2f} t{s.tint:.2f}\nc{s.clipped:.2f} e{s.empty:.2f}"
        draw.text((x0 + 6, y0 + 4), label, fill=color, font=font, stroke_width=2, stroke_fill=0)
    return np.asarray(im, dtype=np.float32) / 255.0
