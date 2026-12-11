"""generative/comfy_client: upload the picture with its mask, patch the workflow's nodes by
title, queue it, wait, download the result; clear errors when anything is off."""

import json
import socket

import numpy as np
import pytest
from fake_comfy import FakeComfy, inpaint_workflow

from unfilter.generative import comfy_client
from unfilter.synth.samples import anime_test_image


def masked_picture():
    img = anime_test_image(96, 128, 3)
    mask = np.zeros(img.shape[:2], dtype=bool)
    mask[30:60, 40:90] = True
    return img, mask


def test_run_patches_the_titled_nodes_and_returns_the_painted_picture():
    img, mask = masked_picture()
    with FakeComfy(fill=(0.2, 0.4, 0.6)) as server:
        client = comfy_client.ComfyClient(server.url, poll=0.01)
        out = client.run(inpaint_workflow(), img, mask, prompt="clean cel shading", seed=7)
        (sent,) = server.prompts
    assert out.shape == img.shape and out.dtype == np.float32
    assert np.abs(out[mask] - [0.2, 0.4, 0.6]).max() < 1 / 255
    assert np.abs(out[~mask] - img[~mask]).max() <= 0.5 / 255 + 1e-6  # 8-bit round trip
    titled = {node["_meta"]["title"]: node["inputs"] for node in sent.values()}
    assert titled["unfilter image"]["image"] in server.uploads
    assert titled["unfilter prompt"]["text"] == "clean cel shading"
    assert titled["unfilter seed"]["seed"] == 7
    assert titled["negative"]["text"] == "text, watermark"  # other nodes untouched


def test_own_prompt_is_the_text_typed_in_the_prompt_node():
    workflow = inpaint_workflow()
    assert comfy_client.own_prompt(workflow) == ""
    workflow["3"]["inputs"]["text"] = "Colorize the gray area"
    assert comfy_client.own_prompt(workflow) == "Colorize the gray area"
    workflow["3"]["inputs"]["text"] = ["9", 0]  # the text comes from another node: not known here
    assert comfy_client.own_prompt(workflow) == ""
    workflow["3"]["_meta"]["title"] = "positive"  # no node is titled for the prompt
    assert comfy_client.own_prompt(workflow) == ""


def test_a_server_that_is_not_running_says_so():
    with socket.socket() as sock:  # a port nobody listens on
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    client = comfy_client.ComfyClient(f"http://127.0.0.1:{port}", poll=0.01)
    img, mask = masked_picture()
    with pytest.raises(comfy_client.ComfyError, match="not running"):
        client.run(inpaint_workflow(), img, mask)


def test_is_running_says_whether_comfyui_answers():
    """For the page's status line: a quick look, no error."""
    with FakeComfy() as server:
        assert comfy_client.ComfyClient(server.url).is_running()
    with socket.socket() as sock:  # a port nobody listens on
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    assert not comfy_client.ComfyClient(f"http://127.0.0.1:{port}").is_running()


def test_a_workflow_saved_from_the_editor_asks_for_the_api_export(tmp_path):
    path = tmp_path / "ui.json"
    path.write_text(json.dumps({"nodes": [{"id": 1, "type": "LoadImage"}], "links": []}))
    with pytest.raises(comfy_client.ComfyError, match=r"Export \(API\)"):
        comfy_client.load_workflow(path)


def test_missing_titles_are_named():
    workflow = inpaint_workflow()
    workflow["2"]["_meta"]["title"] = "Load Image"
    img, mask = masked_picture()
    with FakeComfy() as server:
        client = comfy_client.ComfyClient(server.url, poll=0.01)
        with pytest.raises(comfy_client.ComfyError, match="unfilter image"):
            client.run(workflow, img, mask)


def test_the_image_title_can_name_the_size_the_model_works_at(tmp_path):
    """'unfilter image 256' (LaMa), 'unfilter image 512' (SD1.5), ...: still the image node."""
    workflow = inpaint_workflow()
    assert comfy_client.working_size(workflow) == comfy_client.DEFAULT_SIZE == 512
    workflow["2"]["_meta"]["title"] = "Unfilter  Image 256 "  # typed by hand
    assert comfy_client.working_size(workflow) == 256
    patched = comfy_client._patch(workflow, "crop.png", None, None)
    assert patched["2"]["inputs"]["image"] == "crop.png"
    workflow["2"]["_meta"]["title"] = "unfilter image 10"
    path = tmp_path / "tiny_api.json"
    path.write_text(json.dumps(workflow), encoding="utf-8")
    with pytest.raises(comfy_client.ComfyError, match="64 to 4096"):
        comfy_client.load_workflow(path)


def test_the_image_title_can_ask_for_holes_to_be_cut():
    workflow = inpaint_workflow()
    assert not comfy_client.cuts_holes(workflow)
    workflow["2"]["_meta"]["title"] = "unfilter image 256 cut"
    assert comfy_client.cuts_holes(workflow) and comfy_client.working_size(workflow) == 256
    patched = comfy_client._patch(workflow, "crop.png", None, None)
    assert patched["2"]["inputs"]["image"] == "crop.png"
    workflow["2"]["_meta"]["title"] = "unfilter image cut"
    assert comfy_client.cuts_holes(workflow) and comfy_client.working_size(workflow) == 512


def test_errors_from_comfyui_reach_the_caller():
    img, mask = masked_picture()
    with FakeComfy(fail="CUDA out of memory") as server:
        client = comfy_client.ComfyClient(server.url, poll=0.01)
        with pytest.raises(comfy_client.ComfyError, match="CUDA out of memory"):
            client.run(inpaint_workflow(), img, mask)
    broken = inpaint_workflow()
    broken["4"]["class_type"] = "NoSuchNode"
    with FakeComfy() as server:
        client = comfy_client.ComfyClient(server.url, poll=0.01)
        with pytest.raises(comfy_client.ComfyError, match="refused"):
            client.run(broken, img, mask)


def test_a_client_keeps_one_http_client(monkeypatch):
    """A new httpx client builds a TLS context: 202 ms a request on the owner's PC against 4 ms,
    and one crop makes 6 or 7 requests. It adds up now that a picture can take 17 crops."""
    img, mask = masked_picture()
    made = []
    real = comfy_client.httpx.Client

    def counted(*args, **kwargs):
        made.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(comfy_client.httpx, "Client", counted)
    with FakeComfy() as server:
        client = comfy_client.ComfyClient(server.url, poll=0.01)
        client.run(inpaint_workflow(), img, mask)
        client.run(inpaint_workflow(), img, mask)
    assert len(made) == 1


def test_a_run_that_takes_too_long_is_given_up():
    img, mask = masked_picture()
    with FakeComfy(polls_before_done=10_000) as server:
        client = comfy_client.ComfyClient(server.url, poll=0.01, timeout=0.2)
        with pytest.raises(comfy_client.ComfyError, match="no result"):
            client.run(inpaint_workflow(), img, mask)
