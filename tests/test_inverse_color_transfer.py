"""inverse/color_transfer: colour from a reference, only where the colour is gone."""

import numpy as np
from skimage.color import lab2rgb, rgb2lab

from unfilter.inverse import color_transfer
from unfilter.metrics import delta_e
from unfilter.report import Detection, FilterReport
from unfilter.synth.base import box_slices
from unfilter.synth.filters import grayscale_region
from unfilter.synth.samples import anime_test_image

SIZE = 256
BOX = [0.2, 0.2, 0.8, 0.8]


def gray_case(seed: int = 1):
    clean = anime_test_image(SIZE, SIZE, seed)
    gray = grayscale_region.apply(clean, None, box=BOX).img
    rows, cols = box_slices(BOX, clean.shape)
    mask = np.zeros(clean.shape[:2], dtype=bool)
    mask[rows, cols] = True
    report = FilterReport.empty(clean.shape).with_detection(
        Detection("chroma_lost", {}, 1.0, mask=mask)
    )
    return clean, gray, mask, report.with_lost(mask)


def test_the_reference_colours_the_gray_block():
    clean, gray, mask, report = gray_case()
    out, report = color_transfer.apply(gray, report, reference=clean)
    before = delta_e(clean, gray, mask).mean
    after = delta_e(clean, out, mask).mean
    assert after < 0.7 * before
    assert "color_transfer" in report.stages


def test_a_reference_of_another_framing_still_helps():
    clean, gray, mask, report = gray_case(2)
    reference = np.roll(clean, (37, -51), axis=(0, 1))  # same scene, not lined up
    out, _ = color_transfer.apply(gray, report, reference=reference)
    assert delta_e(clean, out, mask).mean < delta_e(clean, gray, mask).mean


def test_only_the_lost_colour_changes_and_brightness_stays():
    clean, gray, mask, report = gray_case(3)
    out, report = color_transfer.apply(gray, report, reference=clean)
    assert np.array_equal(out[~mask], gray[~mask])
    lightness = np.abs(rgb2lab(out)[..., 0] - rgb2lab(gray)[..., 0])[mask]
    assert np.median(lightness) < 1.0
    assert report.lost_info_mask[mask].all()  # a guess, not a recovery: still marked


def test_without_a_reference_colour_comes_from_around_the_block_and_is_called_a_guess():
    clean, gray, mask, report = gray_case(4)
    out, after = color_transfer.apply(gray, report, reference=None)
    assert delta_e(clean, out, mask).mean < 0.5 * delta_e(clean, gray, mask).mean
    assert np.array_equal(out[~mask], gray[~mask])
    assert after.stages == ("color_transfer",)
    assert after.lost_info_mask[mask].all()
    assert any("a guess" in note and "--reference" in note for note in after.notes)


def test_a_whole_gray_picture_with_no_reference_stays_as_it_is_and_says_so():
    clean, *_ = gray_case(4)
    whole = np.ones(clean.shape[:2], dtype=bool)
    report = FilterReport.empty(clean.shape).with_detection(
        Detection("chroma_lost", {}, 1.0, mask=whole)
    )
    flat = grayscale_region.apply(clean, None, box=[0.0, 0.0, 1.0, 1.0]).img
    out, after = color_transfer.apply(flat, report.with_lost(whole), reference=None)
    assert np.array_equal(out, flat) and after.stages == ()
    assert any("--reference" in note for note in after.notes)


def test_told_to_leave_it_the_block_stays_gray():
    """For a workflow that will paint it: a colouring graph must see what is gray."""
    _, gray, _, report = gray_case(4)
    out, after = color_transfer.apply(gray, report, reference=None, spread=False)
    assert np.array_equal(out, gray) and after.stages == ()


def test_without_lost_colour_the_reference_is_not_used():
    clean = anime_test_image(SIZE, SIZE, 5)
    out, report = color_transfer.apply(clean, FilterReport.empty(clean.shape), reference=clean)
    assert np.array_equal(out, clean) and report.stages == ()


def colour_step_at_the_rim(img: np.ndarray, mask: np.ndarray) -> float:
    """Mean a*, b* difference between a pixel just inside the mask and its neighbour just outside:
    what the eye reads as a coloured rectangle."""
    ab = rgb2lab(img)[..., 1:]
    steps = []
    for axis in (0, 1):
        crossing = np.diff(mask.astype(np.int8), axis=axis) != 0
        across = np.abs(np.diff(ab, axis=axis)).sum(-1)
        steps.append(across[crossing])
    return float(np.concatenate(steps).mean())


def not_lined_up(clean: np.ndarray) -> np.ndarray:
    return np.roll(clean, (37, -51), axis=(0, 1))


def test_a_reference_that_does_not_line_up_leaves_no_step_at_the_rim():
    """Its colours are a guess, off by something that varies slowly, and the real colour is known
    all around the hole: the guess is moved to meet it, so no rectangle is left."""
    clean, gray, mask, report = gray_case(2)
    out, after = color_transfer.apply(gray, report, reference=not_lined_up(clean))
    assert colour_step_at_the_rim(out, mask) <= colour_step_at_the_rim(clean, mask) + 1.0
    assert any("spread" in note for note in after.notes)


def test_meeting_the_rim_changes_only_the_lost_colour():
    clean, gray, mask, report = gray_case(3)
    out, report = color_transfer.apply(gray, report, reference=not_lined_up(clean))
    assert np.array_equal(out[~mask], gray[~mask])
    lightness = np.abs(rgb2lab(out)[..., 0] - rgb2lab(gray)[..., 0])[mask]
    assert np.median(lightness) < 1.0
    assert report.lost_info_mask[mask].all()  # still a guess, not a recovery


def test_a_reference_that_lines_up_is_not_moved_to_the_rim():
    """Each pixel has its own colour then. On sample 2, whose neighbours are other colour blocks,
    meeting the rim took the same-shot reference from 17.58 to 26.57 dE."""
    clean, gray, mask, report = gray_case(6)
    tinted = gray.copy()
    tinted[~mask] = tinted[~mask] * np.array([1.0, 0.4, 0.4], dtype=np.float32)  # a wrong rim
    out, _ = color_transfer.apply(tinted, report, reference=clean)
    assert delta_e(clean, out, mask).mean < 0.3 * delta_e(clean, gray, mask).mean


def test_colour_comes_back_from_the_rim_better_than_from_a_reference_of_another_scene():
    """The round trip on what no reference lines up with: clean -> gray block -> nearly clean,
    though the reference shows something else altogether."""
    clean, gray, mask, report = gray_case(7)
    out, _ = color_transfer.apply(gray, report, reference=anime_test_image(SIZE, SIZE, 70))
    assert delta_e(clean, out, mask).mean < 0.5 * delta_e(clean, gray, mask).mean


def two_sides_of_a_line() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat red and flat blue of like lightness, a black line between them, a block across it."""
    picture = np.zeros((120, 160, 3), dtype=np.float32)
    picture[:, :78] = (0.75, 0.25, 0.25)
    picture[:, 82:] = (0.25, 0.35, 0.95)
    lost = np.zeros(picture.shape[:2], dtype=bool)
    lost[30:90, 40:120] = True
    lab = rgb2lab(picture)
    lab[lost, 1:] = 0
    gray = np.clip(lab2rgb(lab), 0, 1).astype(np.float32)
    return picture, gray, lost


def test_colour_stops_at_a_line():
    """Levin et al. 2004: colour spreads between neighbours of like lightness. Without the weights
    the red and the blue run together across the line and the block's middle comes out mauve."""
    picture, gray, lost = two_sides_of_a_line()
    report = FilterReport.empty(picture.shape).with_lost(lost)
    report = report.with_detection(Detection("chroma_lost", {}, 1.0, mask=lost))
    out, _ = color_transfer.apply(gray, report, reference=anime_test_image(120, 160, 3))
    assert delta_e(picture, out, lost).mean < 2.0


def test_a_lightened_block_still_takes_each_regions_colour():
    """eva's and sample 2's gray blocks are lightened, not told, so the block's whole edge jumps in
    lightness. That jump is no line: the same drawing runs on across it, red into red."""
    picture, gray, lost = two_sides_of_a_line()
    lifted = gray.copy()
    lifted[lost] = gray[lost] + 0.33 * (1 - gray[lost])  # a gray screen, as eva_blocks lays it
    report = FilterReport.empty(picture.shape).with_lost(lost)
    report = report.with_detection(Detection("chroma_lost", {}, 1.0, mask=lost))
    out, _ = color_transfer.apply(lifted, report, reference=None)
    hue = lambda img: np.arctan2(*rgb2lab(img)[..., 2:0:-1].transpose(2, 0, 1))  # noqa: E731
    gap = np.abs(np.angle(np.exp(1j * (hue(out) - hue(picture)))))
    assert np.median(gap[35:85, 45:75]) < 0.1 and np.median(gap[35:85, 85:115]) < 0.1


def test_the_blocks_own_gray_next_to_a_mask_that_is_off_lends_no_colour():
    """Block edges are found to about a pixel and JPEG smears colour across them, so the pixels
    right next to the mask can be the block's own gray. Read as the rim, they kept whole regions
    gray (a synthetic block lined up 1 px off came out half coloured)."""
    picture, gray, lost = two_sides_of_a_line()
    mask = np.roll(lost, (1, -1), axis=(0, 1))  # as detect/regions found the edges of a real block
    report = FilterReport.empty(picture.shape).with_lost(mask)
    report = report.with_detection(Detection("chroma_lost", {}, 1.0, mask=mask))
    out, _ = color_transfer.apply(gray, report, reference=None)
    inner = np.zeros(mask.shape, dtype=bool)
    inner[40:85, 45:75] = inner[40:85, 85:115] = True
    assert delta_e(picture, out, inner).mean < 3.0
    assert np.array_equal(out[~mask], gray[~mask])  # what lies outside the mask stays as it was


def test_pixels_marked_lost_do_not_lend_their_colour():
    """Only colour that is really there may spread: next to the block lies another lost strip, its
    pixels bad. They stay as they are, and the block must not take their magenta."""
    clean, gray, mask, _ = gray_case(8)
    strip = np.zeros(mask.shape, dtype=bool)
    strip[:, 205:215] = True  # next to BOX's right edge at 0.8 x 256 = 204.8
    spoilt = gray.copy()
    spoilt[strip] = (1.0, 0.0, 1.0)
    report = FilterReport.empty(clean.shape).with_lost(mask | strip)
    report = report.with_detection(Detection("chroma_lost", {}, 1.0, mask=mask))
    out, _ = color_transfer.apply(spoilt, report, reference=not_lined_up(clean))
    assert np.array_equal(out[strip], spoilt[strip])
    near_strip = np.zeros(mask.shape, dtype=bool)
    near_strip[60:190, 190:204] = True
    assert delta_e(clean, out, near_strip).mean < delta_e(clean, gray, near_strip).mean


def test_a_block_with_no_real_colour_around_it_takes_the_references_colour_of_brightness():
    clean, gray, _, _ = gray_case(4)
    whole = np.ones(clean.shape[:2], dtype=bool)
    report = FilterReport.empty(clean.shape).with_detection(
        Detection("chroma_lost", {}, 1.0, mask=whole)
    )
    flat = grayscale_region.apply(clean, None, box=[0.0, 0.0, 1.0, 1.0]).img
    out, _ = color_transfer.apply(flat, report.with_lost(whole), reference=not_lined_up(clean))
    assert np.abs(rgb2lab(out)[..., 1:]).mean() > 1.0  # coloured, and no crash on nothing to meet


def test_on_flat_lightness_the_spread_keeps_a_plane_and_fills_every_hole():
    """Each unknown pixel ends as the mean of its 4 neighbours, so a plane comes back as it was."""
    rows, cols = np.mgrid[0:60, 0:80].astype(np.float64)
    plane = np.dstack([0.5 * rows + 0.25 * cols, 3.0 - 0.75 * cols])
    inner = np.zeros(rows.shape, dtype=bool)
    inner[10:30, 20:50] = True
    inner[40:50, 5:15] = True
    corner = np.zeros(rows.shape, dtype=bool)
    corner[0:8, 70:80] = True  # the picture's edge gives no colour, so the plane is not kept here
    holes = inner | corner
    spoilt = np.where(holes[..., None], 99.0, plane)
    filled = color_transfer._spread(spoilt, holes, holes, np.full(rows.shape, 50.0))
    assert np.abs(filled - plane)[inner].max() < 1e-6
    assert np.abs(filled - plane)[corner].max() < 10  # filled from its two known sides, no 99
    assert np.array_equal(filled[~holes], plane[~holes])


def test_a_reference_of_the_same_scene_is_lined_up():
    """The source frame, bigger and around the picture: each pixel takes its own colour."""
    import cv2

    clean, gray, mask, report = gray_case(6)
    canvas = np.zeros((420, 520, 3), dtype=np.float32)
    canvas[...] = anime_test_image(420, 520, 99)  # other picture around it
    big = cv2.resize(clean, (320, 320), interpolation=cv2.INTER_CUBIC)  # 1.25 x
    canvas[60:380, 130:450] = np.clip(big, 0, 1)
    out, report = color_transfer.apply(gray, report, reference=canvas)
    assert delta_e(clean, out, mask).mean < 0.3 * delta_e(clean, gray, mask).mean
    assert any("lined up" in note for note in report.notes)
