"""pipeline.run: detect + undo, stage by stage, in reverse order of the edits."""

import json
from io import BytesIO

import numpy as np
from fake_comfy import FakeComfy, inpaint_workflow
from PIL import Image
from skimage.color import rgb2lab

from unfilter import pipeline
from unfilter.generative import comfy_client
from unfilter.generative.fill import FillOptions
from unfilter.metrics import psnr
from unfilter.synth.base import box_slices
from unfilter.synth.filters import (
    blend_overlay,
    glitch_bars,
    grain,
    grayscale_region,
    rgb_split,
    scanlines,
)
from unfilter.synth.presets import EVA_TINTS
from unfilter.synth.samples import anime_test_image


def edited(seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """(clean, clean -> scanlines -> rgb_split -> grain): the end of the neon preset's chain."""
    clean = anime_test_image(256, 256, seed)
    img = scanlines.apply(clean, None, period=3, thickness=1, strength=0.3, offset=1).img
    img = rgb_split.apply(img, None, shift_r=[4.0, -2.0], shift_b=[-3.0, 1.5]).img
    img = grain.apply(img, None, sigma=0.03, mono=False, noise_seed=5).img
    return clean, img


def test_clean_picture_passes_untouched():
    clean = anime_test_image(128, 128, 1)
    out, report = pipeline.run(clean)
    assert np.array_equal(out, clean) and report.stages == ()


def test_edits_are_undone_in_reverse_order():
    clean, img = edited()
    out, report = pipeline.run(img)
    assert report.stages == ("denoise", "align", "notch")
    kept = ~report.lost_info_mask
    assert psnr(clean, out, kept) > psnr(clean, img, kept) + 10.0


def test_bars_then_split_are_undone():
    """The cyber preset's order: glitch bars, then an RGB split."""
    clean = anime_test_image(256, 256, 7)
    bars = [
        {"y": 40.5 / 256, "height": 30, "shift": 35, "channel": "all", "fill": "wrap"},
        {"y": 150.5 / 256, "height": 20, "shift": -50, "channel": "all", "fill": "wrap"},
    ]
    img = glitch_bars.apply(clean, None, bars=bars).img
    img = rgb_split.apply(img, None, shift_r=[4.0, 0.0], shift_b=[-3.0, 0.0]).img
    out, report = pipeline.run(img)
    assert report.stages[:2] == ("align", "glitch")
    kept = ~report.lost_info_mask
    assert psnr(clean, out, kept) > psnr(clean, img, kept) + 10.0


BOX = [0.3, 0.25, 0.75, 0.7]


def test_colour_blocks_are_undone():
    clean = anime_test_image(320, 320, 8)
    params = {"mode": "multiply", "color": EVA_TINTS["maroon"], "opacity": 0.6, "box": BOX}
    img = blend_overlay.apply(clean, None, **params).img
    out, report = pipeline.run(img, untouched=(4, 4))  # the owner points at untouched sky
    assert "blocks" in report.stages
    kept = ~report.lost_info_mask
    assert psnr(clean, out, kept) > psnr(clean, img, kept) + 10.0


def test_a_reference_colours_a_gray_block():
    clean = anime_test_image(320, 320, 9)
    gray = grayscale_region.apply(clean, None, box=BOX).img
    img = blend_overlay.apply(gray, None, mode="screen", color=[0.55] * 3, opacity=0.6, box=BOX)
    without, _ = pipeline.run(img.img)
    nearby = clean.copy()  # the same scene a moment later: not the very picture
    nearby[:, :160] = np.roll(clean[:, :160], 25, axis=0)  # the left half has moved
    out, report = pipeline.run(img.img, reference=nearby)
    assert report.stages[-2:] == ("blocks", "color_transfer")
    rows, cols = box_slices(BOX, clean.shape)
    error = lambda x: np.abs(x[rows, cols] - clean[rows, cols]).mean()  # noqa: E731
    assert error(out) < error(without)


def lightened_gray_block(seed: int = 9) -> tuple[np.ndarray, np.ndarray]:
    clean = anime_test_image(320, 320, seed)
    gray = grayscale_region.apply(clean, None, box=BOX).img
    img = blend_overlay.apply(gray, None, mode="screen", color=[0.55] * 3, opacity=0.6, box=BOX)
    return clean, img.img


def colour_of(img: np.ndarray) -> np.ndarray:
    return rgb2lab(img)[..., 1:]


def test_a_gray_block_takes_its_colour_from_around_it_with_no_reference():
    clean, img = lightened_gray_block()
    out, report = pipeline.run(img)
    assert "color_transfer" in report.stages
    rows, cols = box_slices(BOX, clean.shape)
    before = np.abs(colour_of(img)[rows, cols] - colour_of(clean)[rows, cols]).mean()
    after = np.abs(colour_of(out)[rows, cols] - colour_of(clean)[rows, cols]).mean()
    assert after < 0.7 * before


def test_with_a_workflow_to_paint_it_the_block_reaches_the_workflow_gray():
    """A colouring graph is told to colour what is gray: colour spread first would hide it."""
    _, img = lightened_gray_block()
    rows, cols = box_slices(BOX, img.shape)
    with FakeComfy(fill=(0.5, 0.5, 0.5)) as server:
        client = comfy_client.ComfyClient(server.url, poll=0.01)
        pipeline.run(img, fill=FillOptions(inpaint_workflow(), client=client))
        crop = np.asarray(Image.open(BytesIO(next(iter(server.uploads.values())))))
    hidden = crop[..., 3] == 0
    assert hidden.any()
    channels = crop[hidden][:, :3].astype(np.int16)
    assert np.median(channels.max(axis=1) - channels.min(axis=1)) <= 8  # still gray under the mask


def test_the_saved_result_lists_every_painted_region_and_what_ran(tmp_path):
    """One place writes the restored PNG, for the CLI and the page alike (CLAUDE.md ethics)."""
    from PIL import Image

    from unfilter.report import Detection, FilterReport

    img = anime_test_image(64, 64, 1)
    params = {"regions": [[1, 2, 30, 40]], "workflow": "lama_api", "seed": 4}
    report = FilterReport.empty(img.shape).with_detection(Detection("ai_generated", params, 1.0))
    report = report.with_stage("blocks").with_stage("fill")
    pipeline.save_result(img, report, tmp_path / "out.png")
    with Image.open(tmp_path / "out.png") as im:
        assert im.text["unfilter:restored"] == "true"
        regions = json.loads(im.text["unfilter:ai_generated"])
        assert regions == [{"bbox": [1, 2, 30, 40], "workflow": "lama_api", "seed": 4}]
        assert json.loads(im.text["unfilter:stages"]) == ["blocks", "fill"]


def test_notes_worth_a_look_are_the_guesses_and_the_unsure():
    assert pipeline.worth_a_look("color_transfer: colour of 10 px spread ... (a guess)")
    assert pipeline.worth_a_look("blocks: confidence 0.41 < 0.5; not undone")
    assert not pipeline.worth_a_look("denoise: grain removed")


def test_every_stage_is_saved(tmp_path):
    _, img = edited(4)
    pipeline.run(img, save_dir=tmp_path)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names[:7] == [
        "00_input.png",
        "01_denoise.png",
        "02_align.png",
        "03_glitch.png",
        "04_notch.png",
        "05_blocks.png",
        "06_color_transfer.png",
    ]
    assert "report.json" in names and "lost.png" in names
    saved = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert saved["stages"] == ["denoise", "align", "notch"]


def test_input_is_not_changed():
    _, img = edited(5)
    before = img.copy()
    pipeline.run(img)
    assert np.array_equal(img, before)


def test_bench_can_use_the_pipeline():
    from unfilter.evaluate import RESTORERS, Sample

    clean, img = edited(6)
    sample = Sample("eva_blocks", 0, "synthetic", clean, img, np.zeros(img.shape[:2], bool), [])
    assert RESTORERS["pipeline"](sample).shape == img.shape


def test_the_very_frame_as_reference_is_the_answer():
    """Given the frame the edit was made from, the result is that frame, lined up."""
    import cv2

    clean = anime_test_image(320, 320, 11)
    gray = grayscale_region.apply(clean, None, box=BOX).img
    img = blend_overlay.apply(gray, None, mode="screen", color=[0.55] * 3, opacity=0.6, box=BOX)
    frame = anime_test_image(480, 640, 98).copy()
    frame[40:440, 100:500] = np.clip(
        cv2.resize(clean, (400, 400), interpolation=cv2.INTER_CUBIC), 0, 1
    )
    out, report = pipeline.run(img.img, reference=frame)
    assert report.stages == ("found_original",)
    assert psnr(clean, out) > 28.0  # resampled twice: 320 -> 400 -> 320
    assert not report.lost_info_mask.any()
