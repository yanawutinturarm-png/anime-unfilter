"""2D Fourier helpers shared by detect/fft_peaks and inverse/notch.

Frequencies are in cycles per pixel, f = (fx, fy) with +x right and +y down. A pattern that
repeats every 4 px has |f| = 0.25. The highest frequency a pixel grid can hold is 0.5
(Nyquist); anything faster folds back ("aliases"), so frequencies are compared modulo 1.
"""

import numpy as np

REFINE_STEPS = 3  # zoom rounds of `refine_peak`, each 5x finer: ends at ~0.006 bin
REFINE_GRID = 15  # frequencies tried per axis per round


def periodic_part(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a channel into p + s (Moisan 2011, "periodic plus smooth decomposition").

    The FFT treats the picture as tiled. Where the left edge meets the right edge (and top meets
    bottom) there is a jump, which shows up as a bright cross through the spectrum: right on
    the axis where scanline peaks live. s is the smooth image that holds exactly those jumps;
    p tiles without a seam. Filter p, add s back: no ringing from the picture's border.
    """
    u = channel.astype(np.float64)
    height, width = u.shape
    jumps = np.zeros_like(u)
    jumps[0, :] += u[-1, :] - u[0, :]
    jumps[-1, :] += u[0, :] - u[-1, :]
    jumps[:, 0] += u[:, -1] - u[:, 0]
    jumps[:, -1] += u[:, 0] - u[:, -1]
    # s solves "discrete Laplacian of s = jumps"; in Fourier space the Laplacian is a product,
    # so solving it is a division (the zero frequency is free: s has mean 0).
    q = np.arange(height)[:, None]
    r = np.arange(width)[None, :]
    laplacian = 2 * np.cos(2 * np.pi * q / height) + 2 * np.cos(2 * np.pi * r / width) - 4
    laplacian[0, 0] = 1.0
    s_hat = np.fft.fft2(jumps) / laplacian
    s_hat[0, 0] = 0.0
    smooth = np.real(np.fft.ifft2(s_hat))
    return u - smooth, smooth


def log_spectrum(gray: np.ndarray) -> np.ndarray:
    """log(1 + |FFT|) of the seamless part, zero frequency moved to the centre."""
    periodic, _ = periodic_part(gray)
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(periodic))))


def wrap(f: np.ndarray) -> np.ndarray:
    """Fold frequencies into [-0.5, 0.5): what the pixel grid actually shows (aliasing)."""
    return (np.asarray(f, dtype=np.float64) + 0.5) % 1.0 - 0.5


def windowed(img: np.ndarray) -> np.ndarray:
    """Seamless part times a Hann window, per channel (C, H, W), ready for `refine_peak`."""
    channels = img[None] if img.ndim == 2 else np.moveaxis(img, -1, 0)
    height, width = channels.shape[1:]
    window = np.outer(np.hanning(height), np.hanning(width))
    return np.stack([periodic_part(c)[0] * window for c in channels])


def refine_peak(signal: np.ndarray, f: tuple[float, float]) -> tuple[float, float]:
    """Sub-bin position of the spectrum peak near f, for a `windowed` (C, H, W) signal.

    The FFT only samples frequencies k / size, but a 7.3 px pattern sits between two of them.
    The Fourier sum can be evaluated at ANY frequency, so try a small grid around f, keep the
    strongest, and zoom in. A 1/20-bin error would drift a quarter of a cell over 100 cells.
    """
    height, width = signal.shape[1:]
    fx, fy = float(f[0]), float(f[1])
    span = 1.0 / min(height, width)  # +-1 bin
    x, y = np.arange(width), np.arange(height)
    for _ in range(REFINE_STEPS):
        grid_x = fx + np.linspace(-span, span, REFINE_GRID)
        grid_y = fy + np.linspace(-span, span, REFINE_GRID)
        # sum over x then over y: (15 x H) @ (H x W) @ (W x 15), the 2D Fourier sum on a grid;
        # magnitudes of the channels added (a colour screen may live in one channel only)
        along_x = signal @ np.exp(-2j * np.pi * np.outer(x, grid_x))
        power = np.abs(np.exp(-2j * np.pi * np.outer(grid_y, y)) @ along_x).sum(axis=0)
        iy, ix = np.unravel_index(np.argmax(power), power.shape)
        fx, fy = float(grid_x[ix]), float(grid_y[iy])
        span /= 5
    return fx, fy


def notch_filter(shape: tuple[int, int], freqs, radius: float) -> np.ndarray:
    """Transfer function (unshifted, like np.fft.fft2) with a smooth Gaussian hole of `radius`
    bins at each frequency and at its mirror (a real image's spectrum is symmetric)."""
    height, width = shape
    response = np.ones(shape)
    reach = int(np.ceil(5 * radius))  # beyond 5 sigma the hole is < 0.0004%: leave it out
    offsets = np.arange(-reach, reach + 1)
    for fx, fy in freqs:
        for sx, sy in ((fx, fy), (-fx, -fy)):
            cx, cy = sx * width, sy * height  # centre in bins (sub-bin)
            cols, rows = np.round(cx) + offsets, np.round(cy) + offsets
            dx, dy = cols - cx, rows - cy
            hole = 1.0 - np.exp(-(dy[:, None] ** 2 + dx[None, :] ** 2) / (2.0 * radius**2))
            index = np.ix_(rows.astype(int) % height, cols.astype(int) % width)
            response[index] *= hole
    return response
