"""SCUNet: a learned denoiser for grain that JPEG has already blurred and blocked.

SCUNet (Zhang et al. 2023, "Practical blind image denoising via Swin-Conv-UNet and data
synthesis") was trained on pictures made noisy the way real ones get noisy: grain of any
strength, blur, resizing and JPEG at any quality, in random order. Non-local means only sees
grain at its finest scale, so once JPEG has blurred it, it sees none (eval_denoise, grain +
JPEG: NLM +0.0 dB median, SCUNet +6.3; grain alone +4.2 vs +8.8; eva_blocks' ceiling with the
true block undo 30.5 -> 36.1 dB).

Two things keep it honest on anime frames:
- keep_colours: trained on photos, it pulls neon greens and yellows a little (up to 8 / 255
  over whole flat areas of clean frames), so only its fine-scale change is taken and the
  picture keeps its own colours above KEEP_COLOURS px (clean crops 38.4 -> 39.7 dB median,
  JPEG-only crops then gain 1.4 dB instead of losing);
- removed_level: how much it took out of the flat areas, fine scale only. Grain shows there;
  line art and colour do not. The denoise stage keeps the result only when that is grain;
- within_noise: it also redraws neon edges a little, which costs more than faint grain gains
  (2.6 / 255 grain: 40.3 -> 34.8 dB). Noise of std sigma moves a pixel more than 3 sigma 0.3%
  of the time, so no pixel may change by more than LIMIT sigma: grain +8.6 dB median, worst
  -0.1 (was -5.5); grain + JPEG +6.7, worst +0.5.

The weights (Apache-2.0, from the authors' KAIR release, 72 MB) are downloaded once by
`unfilter fetch-model` into data/models/denoise, sha256-checked, and read with
torch.load(weights_only=True): a .pth is a pickle, and this way it cannot run code. Needs
spandrel (gpu extra) and a CUDA GPU; runs in fp16 (0.3 / 255 from fp32) in TILE px tiles (a 4K
frame in one go wants 12 GB). UNFILTER_LEARNED=off turns it off (the tests do).
"""

import functools
import hashlib
import importlib.util
import os
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(
    os.environ.get("UNFILTER_MODELS") or Path(__file__).resolve().parents[3] / "data/models"
)
WEIGHTS = MODELS / "denoise" / "scunet_color_real_psnr.pth"
URL = "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth"
SHA256 = "fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e"
KEEP_COLOURS = 4.0  # px (Gaussian sigma): coarser than this, the picture keeps its own colours
FLAT_SLOPE = 2 / 255  # per px: flat = a gentler slope than this, 2 px away from any steeper
MIN_FLAT = 500  # px: fewer flat pixels than this and removed_level can't tell
TILE, OVERLAP = 1024, 64  # px
LIMIT = 3.0  # no pixel changes by more than this many noise sigmas


class Unavailable(RuntimeError):
    """The learned denoiser can't run on this PC (the message says why)."""


class FetchError(RuntimeError):
    """The weights could not be downloaded, or were not the file expected."""


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _cuda() -> bool:
    import torch

    return bool(torch.cuda.is_available())


def why_not() -> str | None:
    """None when SCUNet can run here, else why not (for the report and the CLI)."""
    if os.environ.get("UNFILTER_LEARNED", "").lower() == "off":
        return "turned off (UNFILTER_LEARNED=off)"
    missing = [module for module in ("torch", "spandrel") if not _has(module)]
    if missing:
        return f"{' and '.join(missing)} not installed (the owner runs `uv sync --extra gpu`)"
    if not _cuda():
        return "no CUDA GPU"
    if not WEIGHTS.exists():
        return "weights not on this PC (run `uv run unfilter fetch-model` once)"
    return None


@functools.cache
def _model():
    import spandrel
    import torch

    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model = spandrel.ModelLoader().load_from_state_dict(state).eval().cuda()
    return model.half() if model.supports_half else model


def _run(part: np.ndarray) -> np.ndarray:
    import torch

    model = _model()
    dtype = torch.float16 if model.supports_half else torch.float32
    with torch.inference_mode():
        x = torch.from_numpy(np.ascontiguousarray(part)).permute(2, 0, 1)[None]
        y = model(x.cuda().to(dtype))
    return y[0].permute(1, 2, 0).float().clamp(0, 1).cpu().numpy()


def _starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    return [*range(0, length - tile, tile - overlap), length - tile]


def _ramp(length: int, rise: bool, fall: bool, overlap: int) -> np.ndarray:
    """1 inside, rising from ~0 over the first `overlap` px and falling over the last."""
    weight = np.ones(length, np.float32)
    up = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
    if rise:
        weight[:overlap] = up
    if fall:
        weight[-overlap:] = np.minimum(weight[-overlap:], up[::-1])
    return weight


def tiled(
    img: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
    tile: int = TILE,
    overlap: int = OVERLAP,
) -> np.ndarray:
    """fn on overlapping tile x tile parts, cross-faded where they overlap (weights summing to
    1 there), so a part's edge, where the network saw only padding, never shows."""
    height, width = img.shape[:2]
    if height <= tile and width <= tile:
        return fn(img)
    total = np.zeros(img.shape, np.float32)
    weights = np.zeros((height, width, 1), np.float32)
    for y in _starts(height, tile, overlap):
        for x in _starts(width, tile, overlap):
            part = img[y : y + tile, x : x + tile]
            rows = _ramp(part.shape[0], y > 0, y + tile < height, overlap)
            cols = _ramp(part.shape[1], x > 0, x + tile < width, overlap)
            weight = (rows[:, None] * cols[None, :])[..., None]
            total[y : y + part.shape[0], x : x + part.shape[1]] += fn(part) * weight
            weights[y : y + part.shape[0], x : x + part.shape[1]] += weight
    return total / weights


def keep_colours(img: np.ndarray, cleaned: np.ndarray) -> np.ndarray:
    """cleaned's fine scale with img's colours: cleaned + blur(img - cleaned)."""
    pulled = cv2.GaussianBlur(np.float32(img) - cleaned, (0, 0), KEEP_COLOURS)
    return np.clip(cleaned + pulled, 0, 1).astype(np.float32)


def denoise(img: np.ndarray) -> np.ndarray:
    """img with its grain (and the JPEG blocks on it) taken out, its colours kept."""
    reason = why_not()
    if reason is not None:
        raise Unavailable(reason)
    img = np.asarray(img, dtype=np.float32)
    return keep_colours(img, tiled(img, _run))


def within_noise(img: np.ndarray, out: np.ndarray, sigma: float) -> np.ndarray:
    """out, but no pixel further than LIMIT * sigma from img: noise can't have moved it more."""
    reach = np.float32(LIMIT * sigma)
    return np.float32(img) + np.clip(np.float32(out) - img, -reach, reach)


def removed_level(img: np.ndarray, out: np.ndarray) -> float:
    """RMS of the fine-scale change from img to out over out's flat areas (0..1 units); NaN
    when out has fewer than MIN_FLAT flat pixels."""
    gray = cv2.GaussianBlur(cv2.cvtColor(np.float32(out), cv2.COLOR_RGB2GRAY), (0, 0), 1.0)
    # Sobel's 3 x 3 kernels weigh a one-pixel step 8 times: /8 is the slope per pixel
    slope = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)) / 8
    steep = cv2.dilate((slope > FLAT_SLOPE).astype(np.uint8), np.ones((5, 5), np.uint8))
    flat = steep == 0
    if flat.sum() < MIN_FLAT:
        return float("nan")
    removed = np.float32(img) - out
    removed -= cv2.GaussianBlur(removed, (0, 0), KEEP_COLOURS)  # fine scale only
    return float(np.sqrt(np.mean(removed[flat] ** 2)))


def _download(url: str, dest: Path) -> None:
    import httpx

    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        with dest.open("wb") as file:
            for chunk in response.iter_bytes(1 << 20):
                file.write(chunk)


def fetch(path: Path = WEIGHTS, url: str = URL, sha256: str = SHA256) -> Path:
    """Download the weights (online, once); kept only when their sha256 is the pinned one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        _download(url, part)
        digest = hashlib.sha256(part.read_bytes()).hexdigest()
        if digest != sha256:
            raise FetchError(f"downloaded file has sha256 {digest}, not {sha256}: not kept")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return path
