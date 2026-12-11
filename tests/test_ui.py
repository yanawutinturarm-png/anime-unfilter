"""ui/app: the local page where the owner drops a picture in and gets the restored one out. The page
itself is Gradio; what it does is tested here without starting a server."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from fake_comfy import FakeComfy
from PIL import Image

from unfilter.generative import comfy_client
from unfilter.io import save_png
from unfilter.search.exact_frame import Found
from unfilter.search.local_index import LocalHit
from unfilter.synth.base import box_slices
from unfilter.synth.filters import blend_overlay, grayscale_region
from unfilter.synth.samples import anime_test_image
from unfilter.ui import app

BOX = [0.3, 0.25, 0.75, 0.7]


def gray_block_png(folder: Path) -> tuple[np.ndarray, Path]:
    """A picture with a lightened gray block, as eva_blocks and sample 2 have, saved as PNG."""
    clean = anime_test_image(320, 320, 9)
    gray = grayscale_region.apply(clean, None, box=BOX).img
    img = blend_overlay.apply(gray, None, mode="screen", color=[0.55] * 3, opacity=0.6, box=BOX)
    path = folder / "edited.png"
    save_png(img.img, path)
    return clean, path


def test_nothing_leaves_the_pc(monkeypatch):
    """Gradio sends usage numbers home unless told not to, and the project is offline: no share
    link, and only this PC can open the page."""
    import gradio as gr

    started = {}

    def fake_launch(self, **kwargs):
        started.update(kwargs)
        started["env"] = {key: os.environ.get(key) for key in app.OFFLINE}

    monkeypatch.setattr(gr.Blocks, "launch", fake_launch)
    for key in app.OFFLINE:
        monkeypatch.setenv(key, "something else")  # restored after the test
    app.launch(port=7861)
    assert started["env"] == app.OFFLINE
    assert started["share"] is False and started["server_name"] == "127.0.0.1"
    assert app.build().analytics_enabled is False


def test_the_page_uses_fonts_on_this_pc():
    import gradio as gr

    assert not any("//" in sheet for sheet in app.THEME._stylesheets)
    fonts = [*app.THEME._font, *app.THEME._font_mono]
    assert fonts and not any(isinstance(font, gr.themes.GoogleFont) for font in fonts)


def test_a_picture_comes_out_restored_with_a_png_that_says_so(tmp_path):
    clean, path = gray_block_png(tmp_path)
    result = app.restore(path, runs_dir=tmp_path / "runs")
    assert result.output.shape == clean.shape
    with Image.open(result.png) as im:
        assert im.text["unfilter:restored"] == "true"
        assert json.loads(im.text["unfilter:stages"])[-1] == "color_transfer"
    names = [path.name for path, _ in result.stages]
    assert "00_input.png" in names and "06_color_transfer.png" in names
    colour = [row for row in result.rows if row[1] == "color_transfer"]
    assert colour and colour[0][0] == app.LOOK  # a guess: flagged first, where it shows


def test_the_map_shows_what_was_guessed(tmp_path):
    """Green: undone by an inverse. Orange: lost and painted anyway (a guess or AI). Red: lost
    and left as it was."""
    _, path = gray_block_png(tmp_path)
    result = app.restore(path, runs_dir=tmp_path / "runs")
    rows, cols = box_slices(BOX, result.output.shape)
    inside = result.overlay[rows, cols][10:-10, 10:-10].reshape(-1, 3).mean(axis=0)
    assert inside[0] > inside[1] > inside[2]  # orange
    assert result.overlay.shape == result.output.shape


def test_marks_need_a_workflow_to_paint_them(tmp_path):
    _, path = gray_block_png(tmp_path)
    marked = np.zeros((320, 320), dtype=bool)
    marked[10:40, 10:60] = True
    with pytest.raises(ValueError, match="workflow"):
        app.restore(path, marked=marked, runs_dir=tmp_path / "runs")


def test_marks_and_a_workflow_repaint_through_comfyui(tmp_path):
    from fake_comfy import inpaint_workflow

    _, path = gray_block_png(tmp_path)
    graph = tmp_path / "test_api.json"
    graph.write_text(json.dumps(inpaint_workflow()), encoding="utf-8")
    marked = np.zeros((320, 320), dtype=bool)
    marked[10:40, 10:60] = True
    with FakeComfy(fill=(0.2, 0.4, 0.6)) as server:
        client = comfy_client.ComfyClient(server.url, poll=0.01)
        result = app.restore(
            path, marked=marked, workflow=graph, seed=3, runs_dir=tmp_path / "runs", client=client
        )
    with Image.open(result.png) as im:
        regions = json.loads(im.text["unfilter:ai_generated"])
    assert regions and all(region["seed"] == 3 for region in regions)
    assert any(row[1] == "fill" for row in result.rows)


def editor(shape: tuple[int, int], strokes: tuple[slice, slice] | None) -> dict:
    """What gr.ImageEditor hands over: the picture, one RGBA layer of brush strokes, and both."""
    background = np.zeros((*shape, 4), dtype=np.uint8)
    layer = np.zeros((*shape, 4), dtype=np.uint8)
    if strokes is not None:
        layer[strokes] = (255, 0, 255, 255)
    return {"background": background, "layers": [layer], "composite": background}


def test_brush_strokes_become_the_marked_mask():
    mask = app.marked_mask(editor((40, 60), (slice(10, 20), slice(5, 25))), (40, 60))
    assert mask is not None and mask.sum() == 10 * 20 and mask[10:20, 5:25].all()


def test_strokes_on_a_canvas_of_another_size_land_in_the_same_place():
    mask = app.marked_mask(editor((40, 60), (slice(10, 20), slice(5, 25))), (80, 120))
    assert mask.shape == (80, 120) and mask[20:40, 10:50].all() and mask.sum() == 20 * 40


def test_no_strokes_mean_no_mask():
    assert app.marked_mask(editor((40, 60), None), (40, 60)) is None
    assert app.marked_mask(None, (40, 60)) is None


def test_the_workflows_on_offer_are_the_shipped_ones_lama_first():
    offered = app.workflows()
    first, path = next(iter(offered.items()))
    assert "LaMa" in first and path.name == "lama_api.json"
    assert all(path.exists() and path.name.endswith("_api.json") for path in offered.values())


def test_the_point_clicked_is_shown_on_the_picture():
    picture = np.zeros((50, 80, 3), dtype=np.float32)
    shown = app.with_point(picture, (30, 20))
    assert shown[20, 30].max() > 0.5 and shown[0, 0].max() == 0


def test_search_without_an_index_says_how_to_make_one(tmp_path):
    _, path = gray_block_png(tmp_path)
    scenes, said = app.search_scenes(path, index_dir=tmp_path / "no_index", runs_dir=tmp_path)
    assert scenes == [] and "unfilter index" in said


HIT = LocalHit("C:/anime/Episode 6.ts", 1440.0, "whole", 0.93, 0.12)


def test_a_scene_gives_its_very_frame_as_the_reference(monkeypatch):
    frame = np.full((90, 160, 3), 0.25, dtype=np.float32)
    found = Found(Path(HIT.video), 1443.44, frame, frame, 0.9, 0.9, True)
    monkeypatch.setattr(app.exact_frame, "find", lambda img, video, around, window: found)
    reference, said = app.reference_from(HIT, np.zeros((50, 50, 3), dtype=np.float32))
    assert reference is frame
    assert "Episode 6.ts" in said and "24:03.44" in said and "credit" in said.lower()


def test_a_scene_whose_very_frame_is_not_found_still_gives_its_frame(monkeypatch):
    frame = np.full((90, 160, 3), 0.5, dtype=np.float32)
    monkeypatch.setattr(app.exact_frame, "find", lambda img, video, around, window: None)
    monkeypatch.setattr(app, "grab_frame", lambda video, seconds: frame)
    reference, said = app.reference_from(HIT, np.zeros((50, 50, 3), dtype=np.float32))
    assert reference is frame and "24:00" in said
