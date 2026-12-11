"""A synthetic 'clean' picture for tests and contact sheets (no copyrighted content)."""

import numpy as np


def clean_test_image(h: int = 256, w: int = 256, seed: int = 0) -> np.ndarray:
    """Smooth multi-hue gradients plus flat cel-shaded disks, float32 RGB [0, 1].

    Mid-tone colours of many hues everywhere, so every quadrant looks unfiltered.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    img = np.stack(
        [
            0.5 + 0.3 * np.sin(2 * np.pi * (2 * u + 0.3)),
            0.5 + 0.3 * np.sin(2 * np.pi * (2 * v + 0.6)),
            0.5 + 0.3 * np.sin(2 * np.pi * 1.5 * (u + v)),
        ],
        axis=-1,
    )
    for _ in range(12):
        cy, cx, r = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(10, 30)
        img[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = rng.uniform(0.15, 0.85, size=3)
    return img.astype(np.float32)


SSAA = 4  # anime_test_image draws at 4x and averages down: anti-aliased like a real frame


def anime_test_image(h: int = 256, w: int = 256, seed: int = 0) -> np.ndarray:
    """Cel-shaded stand-in for an anime frame: a gradient background, flat-coloured shapes with
    black outlines and a few black strokes (line art). float32 RGB [0, 1].

    Drawn at SSAA x the size and box-averaged down, so edges are anti-aliased like real frames.
    PIL draws without anti-aliasing; those stair-step edges are not band-limited, so any
    sub-pixel resampling of them is lossy by itself (rgb_split + align lost 5-6 dB on them,
    while real Edgerunners crops round-trip at 43+ dB).
    """
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    big_h, big_w = h * SSAA, w * SSAA
    top, bottom = rng.uniform(0.2, 0.9, 3), rng.uniform(0.1, 0.8, 3)
    t = np.linspace(0, 1, big_h, dtype=np.float32)[:, None, None]
    background = (top * (1 - t) + bottom * t) * np.ones((1, big_w, 1), dtype=np.float32)
    im = Image.fromarray((background * 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(im)
    for _ in range(int(rng.integers(6, 12))):
        x0, y0 = rng.uniform(-0.1, 0.9) * big_w, rng.uniform(-0.1, 0.9) * big_h
        x1, y1 = x0 + rng.uniform(0.1, 0.5) * big_w, y0 + rng.uniform(0.1, 0.5) * big_h
        fill = tuple(int(c) for c in rng.integers(20, 236, 3))
        outline = int(rng.integers(2, 4)) * SSAA
        if rng.random() < 0.5:
            draw.ellipse((x0, y0, x1, y1), fill=fill, outline=(0, 0, 0), width=outline)
        else:
            points = [
                (rng.uniform(x0, x1), rng.uniform(y0, y1)) for _ in range(int(rng.integers(3, 6)))
            ]
            draw.polygon(points, fill=fill, outline=(0, 0, 0), width=outline)
    for _ in range(int(rng.integers(3, 7))):
        points = [(rng.uniform(0, big_w), rng.uniform(0, big_h)) for _ in range(3)]
        draw.line(points, fill=(0, 0, 0), width=int(rng.integers(1, 4)) * SSAA)
    return np.asarray(im.resize((w, h), Image.BOX), dtype=np.float32) / 255.0
