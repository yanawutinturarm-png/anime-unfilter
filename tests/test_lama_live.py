"""LaMa in the owner's real ComfyUI (generative/workflows/lama.md). Runs with
`uv run pytest --gpu` while ComfyUI is running with big-lama.pt installed; skipped otherwise,
saying why."""

from pathlib import Path

import httpx
import numpy as np
import pytest
from scipy import ndimage

from unfilter.generative import comfy_client, fill
from unfilter.report import FilterReport

LAMA = Path(comfy_client.__file__).parent / "workflows" / "lama_api.json"
LEFT, RIGHT = (0.9, 0.6, 0.5), (0.3, 0.5, 0.8)


def lama_client() -> comfy_client.ComfyClient:
    client = comfy_client.ComfyClient(poll=0.1)
    try:
        info = httpx.get(f"{client.url}/object_info/INPAINT_LoadInpaintModel", timeout=5).json()
        models = info["INPAINT_LoadInpaintModel"]["input"]["required"]["model_name"]
    except (httpx.HTTPError, ValueError, KeyError):
        pytest.skip(f"no ComfyUI with comfyui-inpaint-nodes at {client.url} (workflows/lama.md)")
    if "big-lama.pt" not in str(models):
        pytest.skip("big-lama.pt is not in ComfyUI/models/inpaint (workflows/lama.md)")
    return client


@pytest.mark.gpu
def test_lama_carries_the_colours_around_a_hole_across_it():
    img = np.empty((320, 320, 3), dtype=np.float32)
    img[:, :160], img[:, 160:] = LEFT, RIGHT
    lost = np.zeros((320, 320), dtype=bool)
    lost[100:180, 120:200] = True  # across the edge between the two colours
    img[lost] = (1.0, 0.9, 0.1)  # yellow "text" over it
    report = FilterReport.empty(img.shape).with_lost(lost)
    options = fill.FillOptions(comfy_client.load_workflow(LAMA), name="lama", client=lama_client())
    out, report = fill.apply(img, report, options)
    assert report.stages == ("fill",), report.notes
    rim = ndimage.distance_transform_edt(~lost) < fill.FEATHER + 1
    assert np.array_equal(out[~rim], img[~rim])  # nothing else changed
    cols = np.arange(320)[None, :]
    for side, colour in ((cols < 152, LEFT), (cols >= 168, RIGHT)):
        assert np.abs(out[lost & side] - colour).max() < 0.05  # each side keeps its colour


@pytest.mark.gpu
def test_lama_carries_stripes_across_a_long_hole():
    """Only a crop at 1:1 can: the mean error was 0.071 cut into 7 pieces and 0.173 in one crop,
    shrunk 4.7x, where 12 px stripes are gone (2026-11-04)."""
    light = (np.arange(1400) // 12) % 2 == 0
    truth = np.where(light[None, :, None], np.float32(LEFT), np.float32(RIGHT)).repeat(400, axis=0)
    lost = np.zeros((400, 1400), dtype=bool)
    lost[300:364, 150:1250] = True
    spoilt = truth.copy()
    spoilt[lost] = (1.0, 0.9, 0.1)
    report = FilterReport.empty(spoilt.shape).with_lost(lost)
    options = fill.FillOptions(comfy_client.load_workflow(LAMA), name="lama", client=lama_client())
    out, report = fill.apply(spoilt, report, options)
    assert len(report.find("ai_generated").params["regions"]) == 7, report.notes
    assert np.abs(out[lost] - truth[lost]).mean() < 0.12
