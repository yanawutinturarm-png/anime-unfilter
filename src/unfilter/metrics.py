"""PSNR, SSIM, CIEDE2000 (the main metric), optional LPIPS and DINOv2 patch distance; each takes an
optional region mask.

Images are float32 RGB in [0, 1]. A mask (bool H x W) limits a metric to those pixels; an empty
mask gives None (nothing to measure). `region_report` measures the "info kept" and "info lost"
parts of a picture separately (docs/PLAN.md section 8).
"""

import functools
import importlib.util
import math
import os
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity

PSNR_CAP = 100.0  # dB; a perfect region is +inf, which would break averages
PATCH = 14  # px a DINOv2 patch covers
MOST_PATCHES = 100  # along a side: attention grows with the square of the patches (VRAM)


@dataclass(frozen=True)
class DeltaE:
    mean: float  # average CIEDE2000; < ~1 invisible, < ~3 hard to see side by side
    p95: float  # 95th percentile: the bad spots the mean hides


def _region(mask: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray:
    return np.ones(shape[:2], dtype=bool) if mask is None else mask.astype(bool)


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    """Peak signal-to-noise ratio in dB, 10 * log10(1 / mean squared error)."""
    region = _region(mask, a.shape)
    if not region.any():
        return None
    mse = float(np.mean((a[region].astype(np.float64) - b[region].astype(np.float64)) ** 2))
    return math.inf if mse == 0.0 else 10.0 * math.log10(1.0 / mse)


def ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    """Structural similarity (1 = same). Computed as a per-pixel map over the whole image
    (each value looks at a 7 x 7 window), then averaged inside the mask."""
    region = _region(mask, a.shape)
    if not region.any():
        return None
    side = min(a.shape[:2])
    window = max(3, min(7, side if side % 2 else side - 1))  # must be odd and fit the image
    _, ssim_map = structural_similarity(
        a, b, channel_axis=-1, data_range=1.0, win_size=window, full=True
    )
    return float(ssim_map.mean(axis=-1)[region].mean())


def delta_e_lab(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 between CIELAB colours (last axis = L, a, b)."""
    return deltaE_ciede2000(lab1, lab2)


def delta_e(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> DeltaE | None:
    """CIEDE2000 colour difference per pixel (sRGB, D65 -> CIELAB), mean and 95th percentile."""
    region = _region(mask, a.shape)
    if not region.any():
        return None
    values = delta_e_lab(rgb2lab(a), rgb2lab(b))[region]
    return DeltaE(float(values.mean()), float(np.percentile(values, 95)))


def lpips(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    """Learned perceptual distance. Not wired up: it needs AlexNet weights downloaded from the
    internet, which the offline-by-default rule does not allow yet. Returns None until an
    explicit one-time fetch step exists (like `unfilter fetch-model`)."""
    return None


@functools.lru_cache(maxsize=1)
def _dinov2(weights: str):
    """DINOv2-small for any picture size, with the frame index's weights; (model, device)."""
    import timm
    import torch

    from unfilter.search import embed

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(
        embed.MODEL_NAME,
        pretrained=True,
        pretrained_cfg_overlay={"file": weights},  # local file only
        num_classes=0,
        img_size=518,
        dynamic_img_size=True,
    )
    return model.eval().to(device), device


def _patch_features(model, device: str, img: np.ndarray):
    """Unit-length features of the picture's patches, shape (rows, cols, features)."""
    import torch

    from unfilter.search import embed

    scale = min(1.0, PATCH * MOST_PATCHES / max(img.shape[:2]))
    rows, cols = (max(int(n * scale) // PATCH, 1) for n in img.shape[:2])
    small = cv2.resize(img, (cols * PATCH, rows * PATCH), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(small).permute(2, 0, 1)[None].float().to(device)
    mean = torch.tensor(embed.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(embed.IMAGENET_STD, device=device).view(1, 3, 1, 1)
    with torch.inference_mode():
        tokens = model.forward_features((x - mean) / std)[0, model.num_prefix_tokens :]
    return torch.nn.functional.normalize(tokens, dim=-1).reshape(rows, cols, -1)


def patch_distance(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    """How different two pictures look to DINOv2, 0 = the same: the cosine distance of its patch
    features, averaged over the patches the mask covers. PSNR prefers a blur to a drawn detail
    that is a little off; this does not. On clean frames it ranked fills as the eye did (LaMa
    0.22, SD1.5's foreign objects 0.47). Uses the frame index's weights, nothing is downloaded;
    None without them or timm, or with UNFILTER_LEARNED=off."""
    region = _region(mask, a.shape)
    if not region.any() or os.environ.get("UNFILTER_LEARNED", "").lower() == "off":
        return None
    from unfilter.search import embed

    if importlib.util.find_spec("timm") is None:
        return None
    try:
        weights = embed.local_weights()
    except embed.ModelMissing:
        return None
    model, device = _dinov2(str(weights))
    first, second = _patch_features(model, device, a), _patch_features(model, device, b)
    rows, cols = first.shape[:2]
    covered = cv2.resize(region.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
    where = covered > 0.5 if (covered > 0.5).any() else covered > 0
    return float((1 - (first * second).sum(-1)).cpu().numpy()[where].mean())


def region_report(clean: np.ndarray, restored: np.ndarray, lost_mask: np.ndarray) -> dict:
    """{"kept": metrics or None, "lost": metrics or None}, split by `lost_mask`."""
    report: dict[str, dict | None] = {}
    for name, region in (("kept", ~lost_mask), ("lost", lost_mask)):
        if not region.any():
            report[name] = None
            continue
        de = delta_e(clean, restored, region)
        report[name] = {
            "share": float(region.mean()),
            "psnr": psnr(clean, restored, region),
            "ssim": ssim(clean, restored, region),
            "de_mean": de.mean,
            "de_p95": de.p95,
        }
    return report
