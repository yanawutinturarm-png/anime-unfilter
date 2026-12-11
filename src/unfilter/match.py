"""Find a picture inside a reference (a frame, a bigger crop), and tell whether it is the very
same picture or only the same scene.

locate: the picture's footprint in the reference, over scale and place, by matching edge
maps (the gradient of the softened luma: recolouring, blocks and grain keep it, so an edit
still matches its source). Searched on small copies, then refined at full size. refine: that
map made exact (ECC, to a fraction of a pixel); line_up: the reference resampled through it
onto the picture's pixels.

same_picture: the lined-up reference split into TILES x TILES tiles, the edge maps compared in
each. The very frame an edit was made from agrees nearly everywhere (sample 2 and Edgerunners
ep 6 at 24:02.87: median tile 0.88, lower quartile 0.85); a frame of the same shot a moment
earlier has parts that moved (24:01.0: 0.71 / 0.67; 23:56: 0.55 / 0.44). A few tiles of an
edit may disagree anyway: a gray block keeps Rec. 709 luma, so an edge between two colours of
nearly equal brightness can vanish (0.33 in one tile of a synthetic gray block).
"""

import cv2
import numpy as np

ALIGNED = 0.5  # edge-map match score from which the picture is found in the reference
SEARCH_SIDE = 480  # px: the scale / offset search runs on copies this big (then refined)
SCALES = np.geomspace(0.35, 1.0, 28)  # picture's footprint / the largest that fits
TILES = 4
SAME_MEDIAN, SAME_QUARTER = 0.8, 0.6  # median and lower quartile of the tiles' agreement
FLAT_TILE = 0.15  # a tile with less edge energy than this share of the median tile is not
#   compared: nothing is drawn there, so grain alone decides (agreement 0.02 on plain sky)
ITERATIONS = 50  # refine: ECC steps at most
STEADY = 1e-5  # refine: ECC stops once a step raises the correlation less than this


def edges(img: np.ndarray) -> np.ndarray:
    """Gradient magnitude of the softened luma: what a block or a recolouring keeps."""
    luma = cv2.cvtColor(np.asarray(img, dtype=np.float32), cv2.COLOR_RGB2GRAY)  # Rec. 601
    gray = cv2.GaussianBlur(luma, (0, 0), 1.5)
    return np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))


def _match(field: np.ndarray, patch: np.ndarray) -> tuple[float, tuple[int, int]]:
    result = cv2.matchTemplate(edges(field), edges(patch), cv2.TM_CCOEFF_NORMED)
    _, score, _, at = cv2.minMaxLoc(result)
    return float(score), at


def locate(
    reference: np.ndarray, img: np.ndarray
) -> tuple[float, tuple[int, int, int, int] | None]:
    """(match score, (left, top, width, height) of img's footprint in the reference); the box
    is None when the picture is not found in it."""
    reference = np.asarray(reference, dtype=np.float32)
    img = np.asarray(img, dtype=np.float32)
    height, width = img.shape[:2]
    biggest = min(reference.shape[0] / height, reference.shape[1] / width)
    shrink = min(1.0, SEARCH_SIDE / max(reference.shape[:2]))
    small_ref = cv2.resize(reference, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    best = (-1.0, 1.0, (0, 0))
    for fraction in SCALES:
        size = (int(width * biggest * fraction * shrink), int(height * biggest * fraction * shrink))
        if min(size) < 24 or size[0] > small_ref.shape[1] or size[1] > small_ref.shape[0]:
            continue
        score, at = _match(small_ref, cv2.resize(img, size, interpolation=cv2.INTER_AREA))
        if score > best[0]:
            best = (score, biggest * fraction, at)
    score, scale, (x, y) = best
    if score < ALIGNED:
        return score, None
    # refine at full size: a little around the coarse answer
    size = (int(round(width * scale)), int(round(height * scale)))
    found = (score, int(x / shrink), int(y / shrink), size)
    margin = int(2 / shrink) + 2
    for factor in np.linspace(0.98, 1.02, 9):
        size = (int(round(width * scale * factor)), int(round(height * scale * factor)))
        x0, y0 = max(int(x / shrink) - margin, 0), max(int(y / shrink) - margin, 0)
        x1 = min(int(x / shrink) + size[0] + margin, reference.shape[1])
        y1 = min(int(y / shrink) + size[1] + margin, reference.shape[0])
        if x1 - x0 < size[0] or y1 - y0 < size[1]:
            continue
        fine, (fx, fy) = _match(reference[y0:y1, x0:x1], cv2.resize(img, size))
        if fine > found[0]:
            found = (fine, x0 + fx, y0 + fy, size)
    score, left, top, (w, h) = found
    return score, (left, top, w, h)


def box_map(box: tuple[int, int, int, int], shape: tuple[int, ...]) -> np.ndarray:
    """2 x 3 map from picture pixel (u, v, 1) to reference pixel for a footprint box: the same
    sampling as cutting the box out and resizing it (pixel centres at +0.5)."""
    left, top, w, h = box
    sx, sy = w / shape[1], h / shape[0]
    return np.array([[sx, 0.0, left - 0.5 + 0.5 * sx], [0.0, sy, top - 0.5 + 0.5 * sy]])


def warp(reference: np.ndarray, mapping: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """The reference sampled at mapping @ (u, v, 1) for every pixel (u, v) of a picture of
    `shape`."""
    mapping = np.asarray(mapping, dtype=np.float64)
    scale = max(np.hypot(*mapping[:, 0]), np.hypot(*mapping[:, 1]))  # reference px per picture px
    reference = np.asarray(reference, dtype=np.float32)
    if scale > 1.02:  # area-average down first, so the warp itself does not alias
        small = cv2.resize(
            reference, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA
        )
        kx, ky = small.shape[1] / reference.shape[1], small.shape[0] / reference.shape[0]
        shrink = np.array([[kx, 0, 0.5 * kx - 0.5], [0, ky, 0.5 * ky - 0.5], [0, 0, 1]])
        mapping, reference = (shrink @ np.vstack([mapping, [0, 0, 1]]))[:2], small
    flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    size = (shape[1], shape[0])
    out = cv2.warpAffine(reference, mapping, size, flags=flags, borderMode=cv2.BORDER_REFLECT)
    return np.clip(out, 0, 1)


def refine(
    reference: np.ndarray, img: np.ndarray, mapping: np.ndarray, iterations: int = ITERATIONS
) -> tuple[np.ndarray, float]:
    """(the map made exact, the correlation of the two edge maps there), or (the map as it
    was, -1) when that fails.

    ECC (Evangelidis & Psarakis 2008): Gauss-Newton steps on the correlation coefficient of
    the edge maps over an affine correction, to a fraction of a pixel. The search grid can't
    do this: a 1% zoom error leaves edges 4 px apart at a 960 px footprint's sides
    (Edgerunners ep 6: tiles' agreement 0.64 -> 0.86 on the very drawing). An optimiser, not a
    fit to measured shifts: from 8 starts the correlation agreed to 0.0005, where tile shifts
    by phase correlation scattered the tiles' agreement over 0.07."""
    mapping = np.asarray(mapping, dtype=np.float64)
    moved = edges(warp(reference, mapping, img.shape))
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, iterations, STEADY)
    step = np.eye(2, 3, dtype=np.float32)
    try:
        cc, step = cv2.findTransformECC(
            edges(img), moved, step, cv2.MOTION_AFFINE, criteria, None, 1
        )
    except cv2.error:  # nothing in common to climb on
        return mapping, -1.0
    return (np.vstack([mapping, [0, 0, 1]]) @ np.vstack([step, [0, 0, 1]]))[:2], float(cc)


def align(reference: np.ndarray, img: np.ndarray) -> tuple[np.ndarray | None, float]:
    """(exact map from img's pixels to the reference's, the edge maps' correlation there), or
    (None, locate's score) when the picture is not found in the reference."""
    score, box = locate(reference, img)
    if box is None:
        return None, score
    plain = box_map(box, img.shape)
    mapping, cc = refine(reference, img, plain)
    return (mapping, cc) if cc >= 0 else (plain, score)


def line_up(reference: np.ndarray, img: np.ndarray) -> tuple[np.ndarray | None, float]:
    """(the reference resampled onto img's pixels, the edge maps' correlation), or (None,
    score) when the picture is not found in it."""
    mapping, score = align(reference, img)
    if mapping is None:
        return None, score
    return warp(reference, mapping, img.shape), score


def tile_agreement(aligned: np.ndarray, img: np.ndarray) -> np.ndarray:
    """Normalised correlation of the two edge maps in each tile that has something drawn in
    it (TILES * TILES tiles at most)."""
    a_edges, b_edges = edges(aligned), edges(img)
    height, width = b_edges.shape
    out, energy = [], []
    for i in range(TILES):
        for j in range(TILES):
            rows = slice(i * height // TILES, (i + 1) * height // TILES)
            cols = slice(j * width // TILES, (j + 1) * width // TILES)
            a = a_edges[rows, cols] - a_edges[rows, cols].mean()
            b = b_edges[rows, cols] - b_edges[rows, cols].mean()
            out.append(float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9)))
            energy.append(float(a_edges[rows, cols].mean()))
    energy = np.array(energy)
    return np.array(out)[energy >= FLAT_TILE * np.median(energy)]


def same_picture(aligned: np.ndarray | None, img: np.ndarray) -> bool:
    """True when the lined-up reference is the very picture img was made from."""
    if aligned is None:
        return False
    agreement = tile_agreement(aligned, img)
    if len(agreement) < TILES * TILES // 2:  # mostly plain: too little to tell
        return False
    median, quarter = np.median(agreement), np.percentile(agreement, 25)
    return bool(median >= SAME_MEDIAN and quarter >= SAME_QUARTER)
