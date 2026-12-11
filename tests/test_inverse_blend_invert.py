"""inverse/blend_invert: each region's blend fitted from its borders, then undone."""

import numpy as np
import pytest

from unfilter.inverse import blend_invert
from unfilter.metrics import psnr
from unfilter.report import Detection, FilterReport
from unfilter.synth.base import box_slices
from unfilter.synth.color import lum
from unfilter.synth.filters import blend_overlay, color_blend, grayscale_region
from unfilter.synth.presets import EVA_TINTS
from unfilter.synth.samples import anime_test_image

SIZE = 320


def box_lines(box, shape=(SIZE, SIZE)) -> list[dict]:
    """The lines around a box (fractions), as detect/regions reports them."""
    rows, cols = box_slices(box, shape)
    height, width = shape
    out = []
    for x in (cols.start, cols.stop):
        if 0 < x < width:
            out.append({"axis": "v", "pos": x, "start": rows.start, "stop": rows.stop})
    for y in (rows.start, rows.stop):
        if 0 < y < height:
            out.append({"axis": "h", "pos": y, "start": cols.start, "stop": cols.stop})
    return out


def blocks(lines: list[dict], confidence: float = 1.0) -> Detection:
    return Detection("color_blocks", {"lines": lines, "regions": []}, confidence)


CORNER = (4, 4)  # (x, y) of a point outside every test block: "this part is untouched"


def undo(img: np.ndarray, lines: list[dict], confidence: float = 1.0, untouched=CORNER):
    report = FilterReport.empty(img.shape).with_detection(blocks(lines, confidence))
    return blend_invert.apply(img, report, untouched=untouched)


BOX = [0.3, 0.25, 0.75, 0.7]
MODES = {
    "multiply": {"mode": "multiply", "color": EVA_TINTS["maroon"], "opacity": 0.6},
    "screen": {"mode": "screen", "color": EVA_TINTS["beige"], "opacity": 0.6},
    "overlay": {"mode": "overlay", "color": EVA_TINTS["red"], "opacity": 0.7},
    "soft_light": {"mode": "soft_light", "color": [0.2, 0.5, 0.8], "opacity": 0.8},
    "normal": {"mode": "normal", "color": [0.1, 0.6, 0.9], "opacity": 0.5},
}


def one_block(kind: str):
    clean = anime_test_image(SIZE, SIZE, 1)
    if kind == "color":
        glitched = color_blend.apply(clean, None, color=EVA_TINTS["teal"], opacity=0.7, box=BOX)
    else:
        glitched = blend_overlay.apply(clean, None, **MODES[kind], box=BOX)
    return clean, glitched, *undo(glitched.img, box_lines(BOX))


@pytest.mark.parametrize("kind", [*MODES, "color"])
def test_one_block_is_undone(kind):
    clean, glitched, restored, report = one_block(kind)
    kept = ~(glitched.lost_mask | report.lost_info_mask)
    assert psnr(clean, restored, kept) > 35.0
    assert "blocks" in report.stages


@pytest.mark.parametrize("kind", ["multiply", "screen", "overlay", "normal", "color"])
def test_the_blend_is_named(kind):
    """(A soft light this gentle is matched as well by normal + opacity: undone right, above,
    but named differently.)"""
    *_, report = one_block(kind)
    fits = report.find("block_fits").params["regions"]
    assert any(f["mode"] == kind for f in fits)


def test_a_gray_block_keeps_its_brightness_and_is_marked_lost():
    clean = anime_test_image(SIZE, SIZE, 2)
    gray = grayscale_region.apply(clean, None, box=BOX).img
    lighten = {"mode": "screen", "color": [0.55] * 3, "opacity": 0.7, "box": BOX}
    img = blend_overlay.apply(gray, None, **lighten).img
    restored, report = undo(img, box_lines(BOX))
    rows, cols = box_slices(BOX, img.shape)
    assert report.lost_info_mask[rows, cols].mean() > 0.95
    # the lightening is undone: the brightness under the block comes back
    assert psnr(lum(clean)[rows, cols], lum(restored)[rows, cols]) > 30.0
    assert report.find("chroma_lost").mask[rows, cols].mean() > 0.95


def test_neighbouring_blocks_are_undone_in_a_chain():
    """untouched | multiply | overlay: the overlay band touches only the multiply band."""
    clean = anime_test_image(SIZE, SIZE, 3)
    left, right = [0.4, 0.0, 0.7, 1.0], [0.7, 0.0, 1.0, 1.0]
    img = blend_overlay.apply(clean, None, **MODES["multiply"], box=left).img
    img = blend_overlay.apply(img, None, **MODES["overlay"], box=right).img
    lines = [
        {"axis": "v", "pos": 128, "start": 0, "stop": SIZE},
        {"axis": "v", "pos": 224, "start": 0, "stop": SIZE},
    ]
    restored, report = undo(img, lines, untouched=(10, 10))
    assert psnr(clean, restored, ~report.lost_info_mask) > 32.0


def test_without_being_told_the_colours_stay_and_the_fits_are_suggested():
    """Which region is untouched cannot be told from the picture alone: no guessing."""
    clean, glitched, _, _ = one_block("multiply")
    restored, report = undo(glitched.img, box_lines(BOX), untouched=None)
    assert np.array_equal(restored, glitched.img) and report.stages == ()
    fits = report.find("block_fits").params["regions"]
    assert any(f["mode"] == "multiply" and f["applied"] is False for f in fits)
    assert any("--untouched" in note for note in report.notes)


def test_without_being_told_a_gray_block_is_still_marked():
    """Its colour is gone whichever region is untouched. On 30 of 80 eva_blocks crops the gray
    block was fitted as gray and then dropped with the other suggestions, so nothing coloured it."""
    clean = anime_test_image(SIZE, SIZE, 2)
    gray = grayscale_region.apply(clean, None, box=BOX).img
    lighten = {"mode": "screen", "color": [0.55] * 3, "opacity": 0.7, "box": BOX}
    img = blend_overlay.apply(gray, None, **lighten).img
    restored, report = undo(img, box_lines(BOX), untouched=None)
    rows, cols = box_slices(BOX, img.shape)
    assert report.find("chroma_lost").mask[rows, cols].mean() > 0.95
    assert report.lost_info_mask[rows, cols].mean() > 0.95
    assert np.array_equal(restored, img)  # not told, so its brightness is left as it is too


def test_a_point_inside_the_block_is_not_taken_for_untouched_colour():
    """Told wrongly (a point in a gray block): nothing is taken as untouched."""
    clean = anime_test_image(SIZE, SIZE, 2)
    gray = grayscale_region.apply(clean, None, box=BOX).img
    restored, report = undo(gray, box_lines(BOX), untouched=(150, 150))
    assert any("not in a coloured block region" in note for note in report.notes)


def test_a_gray_block_is_never_taken_as_untouched():
    """The largest region with colour is taken as untouched, even next to a bigger gray one."""
    clean = anime_test_image(SIZE, SIZE, 4)
    box = [0.0, 0.0, 0.6, 1.0]
    gray = grayscale_region.apply(clean, None, box=box).img
    img = blend_overlay.apply(gray, None, mode="screen", color=[0.55] * 3, opacity=0.6, box=box)
    lines = [{"axis": "v", "pos": 192, "start": 0, "stop": SIZE}]
    restored, report = undo(img.img, lines, untouched=None)
    fits = report.find("block_fits").params
    assert fits["reference"] == 1  # the coloured right-hand side
    assert np.array_equal(restored[:, 192:], img.img[:, 192:])


def test_lines_on_a_clean_picture_change_nothing_much():
    """Regions that are no blend of each other are left as they are."""
    clean = anime_test_image(SIZE, SIZE, 5)
    restored, report = undo(clean, box_lines(BOX))
    assert psnr(clean, restored) > 40.0


def test_uncertain_blocks_are_only_noted():
    clean = anime_test_image(SIZE, SIZE, 6)
    img = blend_overlay.apply(clean, None, **MODES["multiply"], box=BOX).img
    restored, report = undo(img, box_lines(BOX), confidence=0.3)
    assert np.array_equal(restored, img) and report.stages == ()
    assert any("blocks" in note for note in report.notes)


def test_no_detection_changes_nothing():
    img = anime_test_image(64, 64, 7)
    out, report = blend_invert.apply(img, FilterReport.empty(img.shape))
    assert np.array_equal(out, img) and report.stages == ()


def test_a_reference_undoes_blocks_with_nothing_untouched():
    """Every region recoloured (like sample 2): only a reference says what was there."""
    clean = anime_test_image(SIZE, SIZE, 10)
    img = blend_overlay.apply(clean, None, **MODES["multiply"], box=[0.0, 0.0, 0.5, 1.0]).img
    img = blend_overlay.apply(img, None, **MODES["overlay"], box=[0.5, 0.0, 1.0, 1.0]).img
    lines = [{"axis": "v", "pos": 160, "start": 0, "stop": SIZE}]
    report = FilterReport.empty(img.shape).with_detection(blocks(lines))
    restored, report = blend_invert.apply(img, report, reference=clean)
    assert psnr(clean, restored, ~report.lost_info_mask) > 35.0
    assert any("reference" in note for note in report.notes)


@pytest.mark.parametrize("kind", ["multiply", "overlay", "screen", "color"])
def test_pairs_name_the_blend_though_a_third_of_them_disagree(kind):
    """Pixel pairs mirrored across an edge: a third straddle something drawn on one side only
    (random colours here); the robust fit still finds the blend that maps the rest. (Its
    numbers need not be the true ones: multiply's opacity and colour trade off.)"""
    rng = np.random.default_rng(3)
    source = rng.uniform(0.05, 0.95, (900, 3)).astype(np.float32)
    params = MODES.get(kind) or {"color": EVA_TINTS["teal"], "opacity": 0.7}
    theta = np.array([params["opacity"], *params["color"]])
    target = blend_invert.forward(kind, theta, source).astype(np.float32)
    target[::3] = rng.uniform(0.05, 0.95, (300, 3))  # a line on one side only
    mode, found, ratio = blend_invert.fit_pairs(source, target)
    assert mode == kind and ratio < 0.2
    inliers = np.ones(len(source), dtype=bool)
    inliers[::3] = False
    mapped = blend_invert.forward(mode, found, source[inliers])
    assert np.abs(mapped - blend_invert.forward(kind, theta, source[inliers])).max() < 0.02


def test_a_line_drawn_along_a_block_edge_rarely_hides_the_block():
    """A dark line 4 px inside the untouched side puts dark pixels in its strip only: the
    strips' colour distributions no longer match and that fit undid none of these 6 pictures
    to within 2 dE (4 not at all); pixel pairs lose only the pairs through the line."""
    from unfilter.metrics import delta_e

    undone = 0
    for seed in range(6):
        clean = anime_test_image(192, 192, seed).copy()
        clean[:, 92] = 0.05
        params = {"mode": "multiply", "color": EVA_TINTS["red"], "opacity": 0.6}
        img = blend_overlay.apply(clean, None, **params, box=[0.5, 0.0, 1.0, 1.0]).img
        out, _ = undo(img, [{"axis": "v", "pos": 96, "start": 0, "stop": 192}], untouched=(20, 96))
        undone += delta_e(clean[:, 100:], out[:, 100:]).mean < 2.0
    assert undone >= 5


def test_a_strip_with_grain_is_fitted_from_its_distribution():
    """Grain left in a strip (SCUNet off: JPEG'd grain stays) tilts pair fits toward "normal";
    such a region is fitted from the strips' colour distributions, a clean one from pairs."""
    from unfilter.synth.filters import grain

    def fitted_from(report):
        fits = report.find("block_fits").params["regions"]
        return {f.get("fit") for f in fits if f["mode"] != "reference"}

    _, glitched, _, report = one_block("multiply")
    assert fitted_from(report) == {"pairs"}
    grainy = grain.apply(glitched.img, None, sigma=8 / 255, mono=False, noise_seed=2).img
    _, report = undo(grainy, box_lines(BOX))
    assert fitted_from(report) == {"strips"}
