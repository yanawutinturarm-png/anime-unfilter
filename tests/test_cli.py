"""CLI surface: `unfilter --version` works and commands that are not built yet fail loudly."""

import numpy as np
import pytest
from conftest import needs_ffmpeg
from typer.testing import CliRunner

from unfilter import __version__
from unfilter.cli import app

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"unfilter {__version__}"


def test_help_lists_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("search", "quota", "restore", "find-frame", "ui"):
        assert command in result.output


def test_ui_opens_the_page_on_this_pc_unless_told_lan(monkeypatch):
    """--lan lets a phone on the same Wi-Fi in; by default only this PC can open the page."""
    import unfilter.ui.app as page

    calls = []
    monkeypatch.setattr(page, "launch", lambda **kwargs: calls.append(kwargs))
    assert runner.invoke(app, ["ui"]).exit_code == 0
    assert runner.invoke(app, ["ui", "--lan", "--port", "7999"]).exit_code == 0
    assert calls == [{"port": 7860, "lan": False}, {"port": 7999, "lan": True}]


def _edited_png(path, gray=False):
    """A synthetic picture with one colour block (gray: lightened gray), saved as PNG."""
    from unfilter.io import save_png
    from unfilter.synth.filters import blend_overlay, grayscale_region
    from unfilter.synth.presets import EVA_TINTS
    from unfilter.synth.samples import anime_test_image

    clean = anime_test_image(320, 320, 9 if gray else 8)
    box = [0.3, 0.25, 0.75, 0.7]
    if gray:
        img = grayscale_region.apply(clean, None, box=box).img
        img = blend_overlay.apply(img, None, mode="screen", color=[0.55] * 3, opacity=0.6, box=box)
    else:
        params = {"mode": "multiply", "color": EVA_TINTS["maroon"], "opacity": 0.6, "box": box}
        img = blend_overlay.apply(clean, None, **params)
    save_png(img.img, path)
    return clean


def test_restore_writes_the_picture_report_and_stages(tmp_path):
    import json

    from PIL import Image

    _edited_png(tmp_path / "in.png")
    out, report = tmp_path / "out.png", tmp_path / "report.json"
    args = ["restore", str(tmp_path / "in.png"), "-o", str(out), "--report", str(report)]
    args += ["--untouched", "4", "4"]  # a point the owner knows is untouched
    result = runner.invoke(app, [*args, "--runs-dir", str(tmp_path / "runs")])
    assert result.exit_code == 0, result.output
    with Image.open(out) as im:
        assert im.text["unfilter:restored"] == "true"
        assert im.text["unfilter:models"] == "[]"  # no learned model ran (tests: off)
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert "blocks" in saved["stages"]
    (run,) = (tmp_path / "runs").iterdir()
    assert (run / "05_blocks.png").exists()


def test_restore_uses_a_reference_for_lost_colour(tmp_path):
    import json

    from unfilter.io import save_png

    clean = _edited_png(tmp_path / "in.png", gray=True)
    nearby = clean.copy()  # the same scene a moment later: not the very picture
    nearby[:, :160] = np.roll(clean[:, :160], 25, axis=0)  # the left half has moved
    save_png(nearby, tmp_path / "ref.png")
    report = tmp_path / "report.json"
    args = ["restore", str(tmp_path / "in.png"), "--reference", str(tmp_path / "ref.png")]
    args += ["--report", str(report), "--runs-dir", str(tmp_path / "runs")]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(report.read_text(encoding="utf-8"))["stages"][-1] == "color_transfer"
    assert (tmp_path / "in_restored.png").exists()


def _scene_video(tmp_path):
    """A 10 s video, one frame a second: a fixed drawing with a black bar moving 9 px a frame."""
    from conftest import write_test_video

    from unfilter.synth.samples import anime_test_image

    frames = []
    for k in range(10):
        frame = anime_test_image(144, 256, 4).copy()
        frame[30:110, 20 + 9 * k : 34 + 9 * k] = 0.05
        frames.append((frame * 255).astype(np.uint8))
    return write_test_video(tmp_path / "ep01.mp4", frames, fps=1), frames


def _edit_of_frame(frames, k, path):
    """Frame k cropped, its left half tinted maroon, saved as PNG; returns the clean crop."""
    from unfilter.io import save_png
    from unfilter.synth.filters import blend_overlay
    from unfilter.synth.presets import EVA_TINTS

    crop = frames[k][10:130, 40:200].astype(np.float32) / 255
    params = {"mode": "multiply", "color": EVA_TINTS["maroon"], "opacity": 0.6}
    save_png(blend_overlay.apply(crop, None, **params, box=[0.0, 0.0, 0.5, 1.0]).img, path)
    return crop


@needs_ffmpeg
def test_find_frame_saves_the_frame_and_says_when(tmp_path):
    from unfilter.io import load_image

    video, frames = _scene_video(tmp_path)
    crop = _edit_of_frame(frames, 6, tmp_path / "edit.png")
    args = ["find-frame", str(tmp_path / "edit.png"), "--video", str(video), "--at", "0:04"]
    result = runner.invoke(app, [*args, "--window", "4", "--runs-dir", str(tmp_path / "runs")])
    assert result.exit_code == 0, result.output
    assert "FOUND" in result.output and "0:06.00" in result.output and "ep01.mp4" in result.output
    (run,) = (tmp_path / "runs").iterdir()
    assert load_image(run / "frame.png").shape == (144, 256, 3)
    assert load_image(run / "original.png").shape == crop.shape


@needs_ffmpeg
def test_find_frame_fails_loudly_when_the_picture_is_not_there(tmp_path):
    from unfilter.io import save_png
    from unfilter.synth.samples import anime_test_image

    video, _ = _scene_video(tmp_path)
    save_png(anime_test_image(120, 160, 77), tmp_path / "other.png")
    args = ["find-frame", str(tmp_path / "other.png"), "--video", str(video), "--at", "4"]
    result = runner.invoke(app, [*args, "--runs-dir", str(tmp_path / "runs")])
    assert result.exit_code == 1
    assert "not found" in result.output.lower()


@needs_ffmpeg
def test_restore_from_a_video_gives_the_frame_itself(tmp_path):
    import json

    from unfilter.io import load_image

    video, frames = _scene_video(tmp_path)
    crop = _edit_of_frame(frames, 6, tmp_path / "edit.png")
    report = tmp_path / "report.json"
    args = ["restore", str(tmp_path / "edit.png"), "--video", str(video), "--at", "5"]
    args += ["--window", "4", "--report", str(report), "--runs-dir", str(tmp_path / "runs")]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(report.read_text(encoding="utf-8"))["stages"] == ["found_original"]
    assert "0:06.00" in result.output
    restored = load_image(tmp_path / "edit_restored.png")
    assert 10 * np.log10(1 / np.mean((restored - crop) ** 2)) > 30


def test_fetch_model_downloads_each_missing_model_once(monkeypatch, tmp_path):
    from unfilter.inverse import learned_denoise
    from unfilter.search import embed

    monkeypatch.setattr(embed, "local_weights", lambda: tmp_path / "dinov2.safetensors")
    monkeypatch.setattr(learned_denoise, "WEIGHTS", tmp_path / "scunet.pth")
    fetched = []

    def fake_fetch(path):
        fetched.append(path)
        path.write_bytes(b"weights")
        return path

    monkeypatch.setattr(learned_denoise, "fetch", fake_fetch)
    first = runner.invoke(app, ["fetch-model"])
    assert first.exit_code == 0, first.output
    assert fetched == [tmp_path / "scunet.pth"] and "SCUNet" in first.output
    again = runner.invoke(app, ["fetch-model"])
    assert again.exit_code == 0 and len(fetched) == 1  # already there: nothing downloaded


def test_restore_fills_the_lost_part_through_comfyui(tmp_path, monkeypatch):
    import json

    from fake_comfy import FakeComfy, inpaint_workflow
    from PIL import Image

    _edited_png(tmp_path / "in.png", gray=True)  # a gray block: its colour is lost
    workflow = tmp_path / "inpaint_api.json"
    workflow.write_text(json.dumps(inpaint_workflow()), encoding="utf-8")
    out, report = tmp_path / "out.png", tmp_path / "report.json"
    args = ["restore", str(tmp_path / "in.png"), "-o", str(out), "--report", str(report)]
    args += ["--untouched", "4", "4", "--fill", str(workflow), "--seed", "3"]
    with FakeComfy(fill=(0.5, 0.5, 0.5)) as server:
        monkeypatch.setenv("UNFILTER_COMFY_URL", server.url)
        result = runner.invoke(app, [*args, "--runs-dir", str(tmp_path / "runs")])
    assert result.exit_code == 0, result.output
    assert json.loads(report.read_text(encoding="utf-8"))["stages"][-1] == "fill"
    assert "AI-generated" in result.output
    with Image.open(out) as im:
        (region,) = json.loads(im.text["unfilter:ai_generated"])
    assert region["workflow"] == "inpaint_api" and region["seed"] == 3 and len(region["bbox"]) == 4


def test_restore_keeps_the_text_in_the_prompt_node_unless_you_give_one(tmp_path, monkeypatch):
    import json

    from fake_comfy import FakeComfy, inpaint_workflow

    from unfilter.generative.fill import PROMPT

    _edited_png(tmp_path / "in.png", gray=True)
    graph = inpaint_workflow()
    workflow = tmp_path / "inpaint_api.json"

    def sent(text, *extra):
        graph["3"]["inputs"]["text"] = text
        workflow.write_text(json.dumps(graph), encoding="utf-8")
        args = ["restore", str(tmp_path / "in.png"), "-o", str(tmp_path / "out.png")]
        args += ["--untouched", "4", "4", "--fill", str(workflow), *extra]
        with FakeComfy() as server:
            monkeypatch.setenv("UNFILTER_COMFY_URL", server.url)
            result = runner.invoke(app, [*args, "--runs-dir", str(tmp_path / "runs")])
            assert result.exit_code == 0, result.output
            return server.prompts[0]["3"]["inputs"]["text"]

    assert sent("") == PROMPT
    assert sent("Colorize it") == "Colorize it"
    assert sent("Colorize it", "--prompt", "mine") == "mine"


@pytest.mark.parametrize("style", ["black and white", "white on a transparent layer"])
def test_restore_repaints_what_you_mark(tmp_path, monkeypatch, style):
    """--mask: white = repaint (text over the picture: nothing under it can be brought back),
    even a mark under 0.5% of the picture."""
    import json

    from fake_comfy import FakeComfy, inpaint_workflow
    from PIL import Image

    from unfilter.io import load_image, save_png
    from unfilter.synth.samples import anime_test_image

    save_png(anime_test_image(160, 200, 4), tmp_path / "in.png")
    mark = np.zeros((160, 200), dtype=np.uint8)
    mark[20:28, 30:46] = 255  # 0.4% of the picture
    if style == "black and white":
        Image.fromarray(mark).save(tmp_path / "mask.png")
    else:
        rgba = np.dstack([np.full((160, 200, 3), 255, dtype=np.uint8), mark])
        Image.fromarray(rgba, "RGBA").save(tmp_path / "mask.png")
    workflow = tmp_path / "lama_api.json"
    workflow.write_text(json.dumps(inpaint_workflow()), encoding="utf-8")
    out, report = tmp_path / "out.png", tmp_path / "report.json"
    args = ["restore", str(tmp_path / "in.png"), "-o", str(out), "--report", str(report)]
    args += ["--fill", str(workflow), "--mask", str(tmp_path / "mask.png")]
    with FakeComfy(fill=(0.2, 0.4, 0.6)) as server:
        monkeypatch.setenv("UNFILTER_COMFY_URL", server.url)
        result = runner.invoke(app, [*args, "--runs-dir", str(tmp_path / "runs")])
    assert result.exit_code == 0, result.output
    assert np.abs(load_image(out)[20:28, 30:46] - (0.2, 0.4, 0.6)).max() < 1 / 255
    detections = json.loads(report.read_text(encoding="utf-8"))["detections"]
    assert "marked" in [d["type"] for d in detections]
    with Image.open(out) as im:
        (region,) = json.loads(im.text["unfilter:ai_generated"])
    assert region["bbox"] == [30, 20, 46, 28]


def test_restore_refuses_a_mask_it_cannot_use(tmp_path):
    import json

    from fake_comfy import inpaint_workflow
    from PIL import Image

    _edited_png(tmp_path / "in.png")  # 320 x 320
    Image.fromarray(np.zeros((100, 120), dtype=np.uint8)).save(tmp_path / "mask.png")
    workflow = tmp_path / "inpaint_api.json"
    workflow.write_text(json.dumps(inpaint_workflow()), encoding="utf-8")
    base = ["restore", str(tmp_path / "in.png"), "--runs-dir", str(tmp_path / "runs")]
    base += ["--mask", str(tmp_path / "mask.png")]
    alone = runner.invoke(app, base)
    assert alone.exit_code != 0 and "--fill" in alone.output
    other_size = runner.invoke(app, [*base, "--fill", str(workflow)])
    assert other_size.exit_code != 0 and "120x100" in other_size.output


def test_restore_refuses_a_workflow_saved_from_the_editor(tmp_path):
    import json

    _edited_png(tmp_path / "in.png")
    workflow = tmp_path / "ui.json"
    workflow.write_text(json.dumps({"nodes": [], "links": []}), encoding="utf-8")
    args = ["restore", str(tmp_path / "in.png"), "--fill", str(workflow)]
    result = runner.invoke(app, [*args, "--runs-dir", str(tmp_path / "runs")])
    assert result.exit_code != 0
    assert "Export (API)" in result.output
