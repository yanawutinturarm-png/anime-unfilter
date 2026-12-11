"""Qwen-Image-Edit 2511 in the owner's real ComfyUI (generative/workflows/qwen_edit.md). Runs with
`uv run pytest --gpu` while ComfyUI is running with the files installed; skipped otherwise, saying
why. Each crop takes about half a minute."""

from pathlib import Path

import httpx
import numpy as np
import pytest
from scipy import ndimage

from unfilter.generative import comfy_client, fill
from unfilter.report import FilterReport
from unfilter.synth.samples import anime_test_image

QWEN = Path(comfy_client.__file__).parent / "workflows" / "qwen_edit_api.json"
NEEDED = (
    ("UnetLoaderGGUF", "unet_name", "qwen-image-edit-2511-Q4_K_M.gguf"),
    (
        "LoraLoaderModelOnly",
        "lora_name",
        "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
    ),
    ("CLIPLoader", "clip_name", "qwen_2.5_vl_7b_fp8_scaled.safetensors"),
    ("VAELoader", "vae_name", "qwen_image_vae.safetensors"),
)
YELLOW, MAGENTA = (1.0, 0.9, 0.1), (1.0, 0.0, 1.0)


def qwen_client() -> comfy_client.ComfyClient:
    client = comfy_client.ComfyClient(poll=0.1)
    for node, field, name in NEEDED:
        try:
            info = httpx.get(f"{client.url}/object_info/{node}", timeout=5).json()
            options = info[node]["input"]["required"][field]
        except (httpx.HTTPError, ValueError, KeyError):
            pytest.skip(f"no ComfyUI with {node} at {client.url} (workflows/qwen_edit.md)")
        if name not in str(options):
            pytest.skip(f"{name} is not in ComfyUI/models (workflows/qwen_edit.md)")
    return client


@pytest.mark.gpu
def test_qwen_redraws_the_hole_and_nothing_else_and_never_sees_what_was_under_it():
    """The bad pixels stay in the upload under alpha 0, and LoadImage's IMAGE still shows them. The
    graph paints over them, so two different colours under the hole must give the same picture."""
    img = anime_test_image(512, 512, 3)
    lost = np.zeros(img.shape[:2], dtype=bool)
    lost[150:330, 170:370] = True
    client = qwen_client()
    workflow = comfy_client.load_workflow(QWEN)

    def painted(under, seed):
        spoilt = img.copy()
        spoilt[lost] = under
        report = FilterReport.empty(spoilt.shape).with_lost(lost)
        options = fill.FillOptions(workflow, name="qwen", seed=seed, client=client)
        out, after = fill.apply(spoilt, report, options)
        assert after.stages == ("fill",), after.notes
        return out, spoilt

    first, spoilt = painted(YELLOW, 0)
    other_colour, _ = painted(MAGENTA, 0)
    other_seed, _ = painted(YELLOW, 1)
    rim = ndimage.distance_transform_edt(~lost) < fill.FEATHER + 1
    assert np.array_equal(first[~rim], spoilt[~rim])  # nothing else changed
    assert np.abs(first[lost] - YELLOW).mean() > 0.1  # the yellow is gone
    assert np.abs(first[lost] - other_colour[lost]).max() < 2 / 255  # it never saw them
    assert np.abs(first[lost] - other_seed[lost]).mean() > 1 / 255  # another seed draws differently
