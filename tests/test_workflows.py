"""The workflows shipped in generative/workflows: each one loads, and unfilter can patch it."""

from pathlib import Path

import pytest

from unfilter.generative import comfy_client

FOLDER = Path(comfy_client.__file__).parent / "workflows"
SHIPPED = sorted(path.name for path in FOLDER.glob("*_api.json"))


@pytest.mark.parametrize("name", SHIPPED)
def test_each_shipped_workflow_loads_and_can_be_patched(name):
    workflow = comfy_client.load_workflow(FOLDER / name)
    patched = comfy_client._patch(workflow, "crop.png", "a prompt", 7)
    (image,) = comfy_client._titled(patched, comfy_client.IMAGE)
    assert patched[image]["inputs"]["image"] == "crop.png"
    assert comfy_client._titled(patched, comfy_client.OUTPUT)


@pytest.mark.parametrize(
    ("name", "size", "cut"),
    [
        ("lama_api.json", 256, True),
        ("klein_api.json", 1024, False),
        ("sd15_inpaint_api.json", 512, False),
        ("qwen_edit_fast_api.json", 768, False),
        ("qwen_edit_api.json", 768, False),
        ("qwen_colorize_api.json", 768, False),
    ],
)
def test_each_shipped_workflow_names_its_models_size_and_if_holes_are_cut(name, size, cut):
    """LaMa 256 (its node's size), SD1.5 512, the Qwen graph 768 (it scales to 0.6 MP). Only LaMa
    fills from the surroundings: a model that draws draws each piece on its own."""
    workflow = comfy_client.load_workflow(FOLDER / name)
    (image,) = comfy_client._titled(workflow, comfy_client.IMAGE)
    assert workflow[image]["_meta"]["title"] == f"unfilter image {size}{' cut' if cut else ''}"
    assert comfy_client.working_size(workflow) == size
    assert comfy_client.cuts_holes(workflow) is cut


@pytest.mark.parametrize("name", ["klein_api.json", "sd15_inpaint_api.json"])
def test_the_graphs_that_restore_leave_their_prompt_empty_and_get_the_default(name):
    """klein's verdict was measured with the default prompt, so it must keep getting it."""
    workflow = comfy_client.load_workflow(FOLDER / name)
    assert comfy_client.own_prompt(workflow) == ""


def test_the_owners_colouring_graph_keeps_its_own_prompt():
    workflow = comfy_client.load_workflow(FOLDER / "qwen_edit_fast_api.json")
    assert comfy_client.own_prompt(workflow).startswith("Colorize the gray area")


def nodes_of(workflow: dict, class_type: str) -> list[str]:
    return [key for key, node in workflow.items() if node["class_type"] == class_type]


def test_qwen_edit_paints_over_the_hole_itself_so_it_never_sees_the_pixels_under_it():
    """LoadImage's IMAGE keeps the RGB under alpha 0, so the bad pixels are still there. Only the
    nodes that paint them over may read it: everything else reads the painted picture."""
    workflow = comfy_client.load_workflow(FOLDER / "qwen_edit_api.json")
    (image,) = comfy_client._titled(workflow, comfy_client.IMAGE)
    readers = [n["class_type"] for n in workflow.values() if [image, 0] in n["inputs"].values()]
    assert sorted(readers) == ["GetImageSize", "ImageCompositeMasked"]
    (painted,) = nodes_of(workflow, "ImageCompositeMasked")
    inputs = workflow[painted]["inputs"]
    assert inputs["destination"] == [image, 0] and inputs["mask"] == [image, 1]
    assert inputs["source"] == [nodes_of(workflow, "EmptyImage")[0], 0]
    (encode,) = nodes_of(workflow, "VAEEncode")
    assert workflow[encode]["inputs"]["pixels"] == [painted, 0]
    for key in nodes_of(workflow, "TextEncodeQwenImageEditPlus"):
        assert workflow[key]["inputs"]["image1"] == [painted, 0]
        assert "vae" not in workflow[key]["inputs"]  # it would force the reference to 1 MP
    assert not nodes_of(workflow, "SetLatentNoiseMask")  # it kept lines of the flat colour


def test_qwen_edits_prompt_names_the_colour_its_graph_paints():
    """It only sees a flat colour where the hole is: a prompt that does not say what that colour
    is drew a person in a jacket and flowers (block, seed 0: 0.296 -> 0.265). Yellow, because gray,
    magenta and bright green left the outlines of sample 3's letters on some or all seeds."""
    workflow = comfy_client.load_workflow(FOLDER / "qwen_edit_api.json")
    (flat,) = nodes_of(workflow, "EmptyImage")
    assert workflow[flat]["inputs"]["color"] == 0xFFE61A
    assert "yellow" in comfy_client.own_prompt(workflow)
    (prompt,) = comfy_client._titled(workflow, comfy_client.PROMPT)
    patched = comfy_client._patch(workflow, "crop.png", "a prompt", 7)
    assert patched[prompt]["inputs"]["prompt"] == "a prompt"


def test_qwen_edit_is_the_2511_gguf_with_the_4_step_lora():
    workflow = comfy_client.load_workflow(FOLDER / "qwen_edit_api.json")
    by_class = {node["class_type"]: node["inputs"] for node in workflow.values()}
    assert by_class["UnetLoaderGGUF"]["unet_name"] == "qwen-image-edit-2511-Q4_K_M.gguf"
    lora = by_class["LoraLoaderModelOnly"]["lora_name"]
    assert lora == "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
    assert by_class["CLIPLoader"]["clip_name"] == "qwen_2.5_vl_7b_fp8_scaled.safetensors"
    assert by_class["CLIPLoader"]["type"] == "qwen_image"
    assert by_class["VAELoader"]["vae_name"] == "qwen_image_vae.safetensors"
    assert by_class["KSampler"]["steps"] == 4 and by_class["KSampler"]["cfg"] == 1.0
    (seed,) = comfy_client._titled(workflow, comfy_client.SEED)
    assert workflow[seed]["class_type"] == "KSampler"


def test_qwen_colorize_shows_the_picture_as_it_is_and_asks_for_colour():
    """Where only colour was lost the drawing is still there, so the model must see it. generative/
    fill then keeps the lightness and takes only the colour (chroma_lost)."""
    workflow = comfy_client.load_workflow(FOLDER / "qwen_colorize_api.json")
    (image,) = comfy_client._titled(workflow, comfy_client.IMAGE)
    by_class = {node["class_type"]: node["inputs"] for node in workflow.values()}
    assert by_class["VAEEncode"]["pixels"] == [image, 0]
    assert by_class["TextEncodeQwenImageEditPlus"]["image1"] == [image, 0]
    assert "ImageCompositeMasked" not in by_class and "SetLatentNoiseMask" not in by_class
    assert comfy_client.own_prompt(workflow).startswith("Colorize the gray area")
    assert by_class["UnetLoaderGGUF"]["unet_name"] == "qwen-image-edit-2511-Q4_K_M.gguf"


def test_klein_redraws_only_the_hole_of_a_picture_lama_has_filled():
    """Its reference shows the whole picture, so LaMa fills the hole first: no bad pixel reaches
    klein. The noise mask (LoadImage's MASK) keeps the sampler inside the hole."""
    workflow = comfy_client.load_workflow(FOLDER / "klein_api.json")
    (image,) = comfy_client._titled(workflow, comfy_client.IMAGE)
    by_class = {node["class_type"]: node["inputs"] for node in workflow.values()}
    lama = by_class["INPAINT_InpaintWithModel"]
    assert lama["image"] == [image, 0] and lama["mask"] == [image, 1]
    (filled,) = [k for k, n in workflow.items() if n["class_type"] == "INPAINT_InpaintWithModel"]
    assert by_class["VAEEncode"]["pixels"] == [filled, 0]
    assert by_class["SetLatentNoiseMask"]["mask"] == [image, 1]
    assert by_class["UNETLoader"]["unet_name"] == "flux-2-klein-4b-fp8.safetensors"
    assert by_class["CLIPLoader"]["clip_name"] == "qwen_3_4b.safetensors"
    assert by_class["CLIPLoader"]["type"] == "flux2"
    assert by_class["VAELoader"]["vae_name"] == "flux2-vae.safetensors"
    assert by_class["Flux2Scheduler"]["steps"] == 4 and by_class["CFGGuider"]["cfg"] == 1.0
    (seed,) = comfy_client._titled(workflow, comfy_client.SEED)
    assert workflow[seed]["class_type"] == "RandomNoise"
    patched = comfy_client._patch(workflow, "crop.png", "a prompt", 7)
    assert patched[seed]["inputs"]["noise_seed"] == 7
    (prompt,) = comfy_client._titled(workflow, comfy_client.PROMPT)
    assert patched[prompt]["inputs"]["text"] == "a prompt"


def test_lama_fills_the_transparent_pixels_with_big_lama():
    workflow = comfy_client.load_workflow(FOLDER / "lama_api.json")
    (image,) = comfy_client._titled(workflow, comfy_client.IMAGE)
    (seed,) = comfy_client._titled(workflow, comfy_client.SEED)
    inpaint = workflow[seed]
    assert inpaint["class_type"] == "INPAINT_InpaintWithModel"
    assert inpaint["inputs"]["image"] == [image, 0]
    assert inpaint["inputs"]["mask"] == [image, 1]  # LoadImage's MASK: the transparent pixels
    loader = workflow[inpaint["inputs"]["inpaint_model"][0]]
    assert loader["class_type"] == "INPAINT_LoadInpaintModel"
    assert loader["inputs"]["model_name"] == "big-lama.pt"
    (output,) = comfy_client._titled(workflow, comfy_client.OUTPUT)
    assert workflow[output]["inputs"]["images"] == [seed, 0]
