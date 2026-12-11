"""Image I/O: float32 RGB in [0, 1], shape (H, W, 3); PNG export with `unfilter:restored`."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def load_image(path: str | Path) -> np.ndarray:
    """Load any image as float32 RGB in [0, 1], shape (H, W, 3), rotated upright per EXIF."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)  # phone photos store rotation as a tag
        if im.mode == "P":
            im = im.convert("RGBA")  # palette images may hide transparency in the palette
        if "A" in im.getbands():
            # Transparent pixels carry no usable color: put them on white.
            white = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(white, im.convert("RGBA"))
        rgb = im.convert("RGB")
    return np.asarray(rgb, dtype=np.float32) / 255.0


def to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


def save_png(img: np.ndarray, path: str | Path) -> None:
    """Save a float RGB [0, 1] image as an 8-bit PNG (intermediate stage images)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(img), "RGB").save(path)


def save_restored(
    img: np.ndarray,
    path: str | Path,
    stages: list[str] | tuple[str, ...] = (),
    ai_regions: list | tuple = (),
    models: list[str] | tuple[str, ...] = (),
) -> None:
    """Save a restored picture as an 8-bit PNG that says so (CLAUDE.md ethics rules):
    `unfilter:restored` = "true", `unfilter:ai_generated` = JSON list of the regions a
    generative model painted (none until Phase 4), `unfilter:stages` = JSON list of the stages
    applied, `unfilter:models` = JSON list of the learned models that changed pixels without
    painting anything new (e.g. "SCUNet (denoise)"). Other programs keep showing it as a
    normal picture."""
    import json

    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text("unfilter:restored", "true")
    info.add_text("unfilter:ai_generated", json.dumps(list(ai_regions)))
    info.add_text("unfilter:stages", json.dumps(list(stages)))
    info.add_text("unfilter:models", json.dumps(list(models)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(img), "RGB").save(path, pnginfo=info)
