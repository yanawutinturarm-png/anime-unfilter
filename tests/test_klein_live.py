"""FLUX.2 klein in the owner's real ComfyUI (generative/workflows/klein.md). Runs with
`uv run pytest --gpu` while ComfyUI is running with the files installed; skipped otherwise,
saying why."""

from pathlib import Path

import httpx
import numpy as np
import pytest
from scipy import ndimage

from unfilter.generative import comfy_client, fill
from unfilter.report import FilterReport
from unfilter.synth.samples import anime_test_image

KLEIN = Path(comfy_client.__file__).parent / "workflows" / "klein_api.json"
NEEDED = (
    ("UNETLoader", "unet_name", "flux-2-klein-4b-fp8.safetensors"),
    ("CLIPLoader", "clip_name", "qwen_3_4b.safetensors"),
    ("VAELoader", "vae_name", "flux2-vae.safetensors"),
    ("INPAINT_LoadInpaintModel", "model_name", "big-lama.pt"),
)
YELLOW = (1.0, 0.9, 0.1)


def klein_client() -> comfy_client.ComfyClient:
    client = comfy_client.ComfyClient(poll=0.1)
    for node, field, name in NEEDED:
        try:
            info = httpx.get(f"{client.url}/object_info/{node}", timeout=5).json()
            options = info[node]["input"]["required"][field]
        except (httpx.HTTPError, ValueError, KeyError):
            pytest.skip(f"no ComfyUI with {node} at {client.url} (workflows/klein.md)")
        if name not in str(options):
            pytest.skip(f"{name} is not in ComfyUI/models (workflows/klein.md)")
    return client


@pytest.mark.gpu
def test_klein_redraws_the_hole_and_nothing_else_and_a_seed_repeats():
    img = anime_test_image(512, 512, 3)
    lost = np.zeros(img.shape[:2], dtype=bool)
    lost[150:330, 170:370] = True
    spoilt = img.copy()
    spoilt[lost] = YELLOW  # the model must not be shown this
    client = klein_client()
    workflow = comfy_client.load_workflow(KLEIN)
    report = FilterReport.empty(spoilt.shape).with_lost(lost)

    def painted(seed):
        options = fill.FillOptions(workflow, name="klein", seed=seed, client=client)
        out, after = fill.apply(spoilt, report, options)
        assert after.stages == ("fill",), after.notes
        return out

    first, again, other = painted(0), painted(0), painted(1)
    rim = ndimage.distance_transform_edt(~lost) < fill.FEATHER + 1
    assert np.array_equal(first[~rim], spoilt[~rim])  # nothing else changed
    assert np.abs(first[lost] - YELLOW).mean() > 0.1  # the yellow is gone
    assert np.abs(first - again).max() < 2 / 255  # the same seed repeats (8-bit round trips)
    assert np.abs(first[lost] - other[lost]).mean() > 1 / 255  # another seed draws differently
