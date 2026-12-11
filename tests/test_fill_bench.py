"""generative/fill_bench: holes in clean frames, so a fill workflow can be judged by the truth."""

import json
from io import BytesIO

import numpy as np
import pytest
from fake_comfy import FakeComfy, inpaint_workflow
from PIL import Image
from scipy import ndimage
from skimage.color import rgb2lab

from unfilter.generative import comfy_client, fill_bench
from unfilter.io import load_image, save_png


def box_of(mask):
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return rows[-1] + 1 - rows[0], cols[-1] + 1 - cols[0]


def test_the_holes_are_the_shapes_they_say():
    holes = fill_bench.holes(1080, 1920)
    assert box_of(holes["band"]) == (64, 1100)
    assert box_of(holes["block"]) == (340, 460)
    assert box_of(holes["wide"]) == (150, 1500)
    assert box_of(holes["thick"]) == (220, 1000)
    assert holes["band"].sum() == 64 * 1100  # solid
    assert 0 < holes["text"].sum() < 0.1 * holes["text"].size  # letters, not a bar
    assert np.array_equal(holes["gray"], holes["block"])  # the same place, only the colour goes


def a_frame(path, height=1080, width=1920, seed=0):
    """A cheap clean frame: gradients and a few flat shapes."""
    rows, cols = np.mgrid[0:height, 0:width].astype(np.float32)
    img = np.dstack([cols / width, rows / height, 0.5 * np.ones_like(rows)])
    img[200:500, 400 + seed : 900] = (0.9, 0.7, 0.6)
    save_png(img, path)


def bench(server, tmp_path, frames, **kwargs):
    workflow = inpaint_workflow()
    workflow["2"]["_meta"]["title"] = "unfilter image 256 cut"
    client = comfy_client.ComfyClient(server.url, poll=0.01)
    args = {"seeds": (0,), "shapes": ("band",), "letters": None, "prompt": "clean"}
    return fill_bench.run(
        frames, workflow, "test fill", client, tmp_path / "out", **{**args, **kwargs}
    )


def test_a_run_measures_each_frame_shape_and_seed_and_keeps_what_it_saw(tmp_path):
    a_frame(tmp_path / "one.png")
    with FakeComfy(fill=(0.2, 0.4, 0.6)) as server:
        rows = bench(server, tmp_path, [tmp_path / "one.png"], seeds=(0, 1))
        (first, second) = server.prompts[0], server.prompts[-1]
    seeds = [n["inputs"]["seed"] for n in (first["6"], second["6"])]
    assert seeds == [0, 1]
    assert [(r.frame, r.shape, r.seed) for r in rows] == [("one", "band", 0), ("one", "band", 1)]
    assert rows[0].crops == 7 and rows[0].outside == 0  # nothing outside the rim changed
    assert 5 < rows[0].psnr < 40
    assert rows[0].distance is None  # no model outside @gpu tests
    assert (tmp_path / "out" / "one_band.png").exists()
    saved = json.loads((tmp_path / "out" / "table.json").read_text(encoding="utf-8"))
    assert saved[0]["psnr"] == rows[0].psnr
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "test fill" in report and "| band |" in report and "| - |" in report


def test_the_letters_are_the_owners_mask_on_a_square_of_the_frame(tmp_path):
    a_frame(tmp_path / "one.png")
    mark = np.zeros((736, 736), dtype=np.uint8)
    mark[100:160, 100:500] = 255
    Image.fromarray(mark).save(tmp_path / "letters.png")
    with FakeComfy(fill=(0.2, 0.4, 0.6)) as server:
        rows = bench(
            server,
            tmp_path,
            [tmp_path / "one.png"],
            shapes=("letters",),
            letters=tmp_path / "letters.png",
        )
    assert rows[0].shape == "letters" and rows[0].crops >= 1 and rows[0].outside == 0
    assert (tmp_path / "out" / "one_letters.png").exists()


def test_without_the_letters_mask_that_shape_is_skipped_and_the_report_says_so(tmp_path):
    a_frame(tmp_path / "one.png")
    with FakeComfy(fill=(0.2, 0.4, 0.6)) as server:
        rows = bench(server, tmp_path, [tmp_path / "one.png"], shapes=("letters", "band"))
    assert [r.shape for r in rows] == ["band"]
    assert "letters: skipped" in (tmp_path / "out" / "report.md").read_text(encoding="utf-8")


def test_the_gray_shape_takes_the_colour_away_and_scores_only_the_colour_that_comes_back(tmp_path):
    """Sample 2's gray block: the drawing is still there, only its colour is lost. So the workflow
    is shown the gray picture, not yellow, and generative/fill keeps the lightness (chroma_lost)."""
    a_frame(tmp_path / "one.png")
    truth = load_image(tmp_path / "one.png")
    lost = fill_bench.holes(*truth.shape[:2])["gray"]
    with FakeComfy(fill=(0.2, 0.4, 0.6)) as server:
        rows = bench(server, tmp_path, [tmp_path / "one.png"], shapes=("gray",))
        (crop,) = [np.asarray(Image.open(BytesIO(upload))) for upload in server.uploads.values()]
    assert [(r.shape, r.crops, r.outside) for r in rows] == [("gray", 1, 0)]
    # A scaled crop hides 2 px more than the hole, so look a little inside it.
    inside = ndimage.binary_erosion(crop[..., 3] == 0, iterations=4)
    assert np.ptp(crop[inside][:, :3].astype(int), axis=1).max() <= 2  # gray: no colour to see
    assert rows[0].delta_e > 1  # the one flat colour the fake paints is not the truth's
    assert (tmp_path / "out" / "one_gray.png").exists()
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "| gray |" in report
    assert f"{rows[0].delta_e:.2f}" in report

    gray = fill_bench._greyed(truth, lost)
    assert np.array_equal(gray[~lost], truth[~lost])
    assert np.abs(rgb2lab(gray)[..., 0] - rgb2lab(truth)[..., 0])[lost].max() < 0.5


def test_a_comfyui_that_is_down_stops_the_run_instead_of_scoring_the_spoilt_picture(tmp_path):
    a_frame(tmp_path / "one.png")
    with (
        FakeComfy(fail="CUDA out of memory") as server,
        pytest.raises(RuntimeError, match="CUDA out of memory"),
    ):
        bench(server, tmp_path, [tmp_path / "one.png"])
