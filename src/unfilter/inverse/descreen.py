"""Descreen a colour / AM halftone: keep only what the screen could carry.

An AM screen samples the picture once per cell: each cell's ink area is the picture's tone
there. As with any sampling, the picture's spectrum is repeated around every lattice point
and the copies overlap past half-way. What can come back is the part of the spectrum closer
to zero than to any other lattice point (the "Brillouin zone": a square or hexagon around
0). Keep that with a smooth edge, drop the rest - per channel, only inside the screen's
mask. Detail finer than a cell is gone; those pixels go to lost_info_mask.

Unlike inverse/notch's fold, this blurs at the cell scale: it is for screens whose dots
follow the picture (the fold, a fixed pattern divided out, cannot undo those).
"""

import numpy as np
from scipy import ndimage

from unfilter.report import Detection
from unfilter.spectrum import periodic_part

SOFT = 0.08  # width of the zone's edge, as a share of the lattice's lowest frequency
REACH = 3  # lattice points i, j in -REACH..REACH bound the zone
LOST_WEIGHT = 0.5  # where the descreen weighs more than this, finer detail is gone


def zone_response(shape: tuple[int, int], f1, f2) -> np.ndarray:
    """Transfer function (unshifted, like np.fft.fft2): ~1 inside the zone around 0, ~0
    nearer to any other lattice point i * f1 + j * f2 (frequencies fold back past 0.5)."""
    height, width = shape
    ky = np.fft.fftfreq(height)[:, None]
    kx = np.fft.fftfreq(width)[None, :]
    f1, f2 = np.asarray(f1, dtype=np.float64), np.asarray(f2, dtype=np.float64)
    nearest = np.full(shape, np.inf)
    for i in range(-REACH, REACH + 1):
        for j in range(-REACH, REACH + 1):
            if i or j:
                g = i * f1 + j * f2
                dx = (kx - g[0] + 0.5) % 1.0 - 0.5
                dy = (ky - g[1] + 0.5) % 1.0 - 0.5
                nearest = np.minimum(nearest, np.hypot(dx, dy))
    margin = nearest - np.hypot(kx, ky)  # > 0 inside the zone
    soft = SOFT * min(np.hypot(*f1), np.hypot(*f2))
    return 1.0 / (1.0 + np.exp(-np.clip(margin / soft, -50, 50)))


def zone_lowpass(img: np.ndarray, f1, f2) -> np.ndarray:
    """The whole picture low-passed to the screen's zone, per channel (seamless part filtered,
    smooth part added back: no ringing from the picture's border)."""
    response = zone_response(img.shape[:2], f1, f2)
    out = np.empty(img.shape, dtype=np.float32)
    for c in range(img.shape[2]):
        periodic, smooth = periodic_part(img[..., c])
        out[..., c] = np.real(np.fft.ifft2(np.fft.fft2(periodic) * response)) + smooth
    return np.clip(out, 0.0, 1.0)


def weight_map(shape: tuple[int, int], mask: np.ndarray | None, cell: float) -> np.ndarray:
    """1 where the screen is, grown by half a cell and faded over another half (its edge
    dots); the presence map is already ~1.5 cells wider than the screen itself."""
    if mask is None:
        return np.ones(shape)
    # stray specks of the presence map (picture detail that happened to beat the controls)
    # are not a screen: keep only pieces of at least 2 x 2 cells
    labels, count = ndimage.label(mask)
    sizes = ndimage.sum(mask, labels, np.arange(1, count + 1))
    mask = np.isin(labels, 1 + np.flatnonzero(sizes >= (2 * cell) ** 2))
    grown = ndimage.binary_dilation(mask, iterations=max(1, round(cell / 2)))
    return np.clip(ndimage.gaussian_filter(grown.astype(np.float64), cell / 2), 0.0, 1.0)


def apply(img: np.ndarray, detection: Detection) -> tuple[np.ndarray, np.ndarray]:
    """(picture descreened inside the detection's mask, bool map of what is now lost)."""
    params = detection.params
    weight = weight_map(img.shape[:2], detection.mask, float(params["cell"]))
    smooth = zone_lowpass(img, params["f1"], params["f2"])
    out = img * (1.0 - weight[..., None]) + smooth * weight[..., None]
    return out.astype(np.float32), weight > LOST_WEIGHT
