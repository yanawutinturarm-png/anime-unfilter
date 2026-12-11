"""jpeg: save and reload as JPEG at a low quality (re-uploaded Pinterest look).

JPEG throws away detail per 8x8 block. Blocks whose average LUMA error is above LOST_ERROR
(measured against the original, which the synthetic filter knows) count as lost; mild blocks
are left to artifact removal. Luma, not RGB: even quality 95 halves the colour resolution
(4:2:0), which smears saturated edges a little but is mostly recoverable; what JPEG truly
destroys is luma detail. (Real Edgerunners frame: quality 50 -> 5% lost, 20 -> 16%, 8 -> 26%.)
"""

from io import BytesIO

import numpy as np
from PIL import Image

from unfilter.io import to_uint8
from unfilter.synth.base import FilterResult, finish
from unfilter.synth.color import lum

LOSSY = True  # at low quality
BLOCK = 8
LOST_ERROR = 0.04  # mean |luma error| of a block, in 0..1 units (~10 levels of 255)


def sample_params(rng: np.random.Generator) -> dict:
    return {"quality": int(rng.integers(8, 51))}


def apply(img: np.ndarray, rng: np.random.Generator, **params) -> FilterResult:
    params = dict(params) or sample_params(rng)
    buffer = BytesIO()
    Image.fromarray(to_uint8(img), "RGB").save(buffer, "JPEG", quality=params["quality"])
    with Image.open(BytesIO(buffer.getvalue())) as im:
        out = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    error = np.abs(lum(out) - lum(img))
    height, width = error.shape
    # Mean error per 8x8 block (pad the edges so partial blocks count too), back to pixels.
    padded = np.pad(error, ((0, -height % BLOCK), (0, -width % BLOCK)), mode="edge")
    blocks = padded.reshape(padded.shape[0] // BLOCK, BLOCK, padded.shape[1] // BLOCK, BLOCK)
    bad = blocks.mean(axis=(1, 3)) > LOST_ERROR
    lost = np.repeat(np.repeat(bad, BLOCK, axis=0), BLOCK, axis=1)[:height, :width]
    return FilterResult(finish(out), params, lost)
