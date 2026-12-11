"""A stand-in for ComfyUI's HTTP API (the endpoints generative/comfy_client.py uses), so the
client and the fill stage are tested without a GPU or a ComfyUI install.

/system_stats, /upload/image (multipart), /prompt, /history/<id>, /view. "Running" a workflow
fills the transparent pixels of the picture uploaded to the node titled "unfilter image" (the
part to repaint) with one colour, and returns that as the output image."""

import io
import json
import threading
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image


class FakeComfy:
    def __init__(
        self,
        fill=(0.5, 0.5, 0.5),
        fail: str | None = None,
        polls_before_done: int = 2,
        fail_from: int = 0,  # with fail: the first prompt (counted from 0) that fails
    ):
        self.fill = np.array(fill)  # one colour, or a row of colours taken one per prompt
        self.fail = fail
        self.fail_from = fail_from
        self.polls_before_done = polls_before_done
        self.uploads: dict[str, bytes] = {}
        self.outputs: dict[str, bytes] = {}
        self.prompts: list[dict] = []  # the workflows received, in order
        self._polls: dict[str, int] = {}
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()

    def _result(self, prompt_id: str) -> dict:
        workflow = self.prompts[int(prompt_id[1:])]
        if self.fail and int(prompt_id[1:]) >= self.fail_from:
            error = ["execution_error", {"exception_message": self.fail, "node_type": "KSampler"}]
            return {"status": {"status_str": "error", "completed": False, "messages": [error]}}
        image_node = next(  # "unfilter image", or "unfilter image 256" with a size
            n for n in workflow.values() if n["_meta"]["title"].startswith("unfilter image")
        )
        rgba = np.asarray(Image.open(io.BytesIO(self.uploads[image_node["inputs"]["image"]])))
        rgb = rgba[..., :3].copy()
        number = int(prompt_id[1:])
        colour = self.fill if self.fill.ndim == 1 else self.fill[number % len(self.fill)]
        rgb[rgba[..., 3] == 0] = np.round(colour * 255).astype(np.uint8)
        name = f"result_{prompt_id}.png"
        buffer = io.BytesIO()
        Image.fromarray(rgb, "RGB").save(buffer, "PNG")
        self.outputs[name] = buffer.getvalue()
        out_id = next(k for k, n in workflow.items() if n["_meta"]["title"] == "unfilter output")
        images = [{"filename": name, "subfolder": "", "type": "output"}]
        status = {"status_str": "success", "completed": True, "messages": []}
        return {"outputs": {out_id: {"images": images}}, "status": status}

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def _send(self, code: int, body, kind="application/json"):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                url = urlparse(self.path)
                if url.path == "/system_stats":
                    return self._send(200, {"system": {"comfyui_version": "fake"}})
                if url.path.startswith("/history/"):
                    prompt_id = url.path.rsplit("/", 1)[1]
                    fake._polls[prompt_id] = fake._polls.get(prompt_id, 0) + 1
                    if fake._polls[prompt_id] <= fake.polls_before_done:
                        return self._send(200, {})
                    return self._send(200, {prompt_id: fake._result(prompt_id)})
                if url.path == "/view":
                    name = parse_qs(url.query)["filename"][0]
                    return self._send(200, fake.outputs[name], "image/png")
                return self._send(404, {"error": "not found"})

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path == "/upload/image":
                    head = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
                    message = BytesParser(policy=default).parsebytes(head + body)
                    for part in message.iter_parts():
                        if part.get_param("name", header="content-disposition") == "image":
                            name = part.get_filename()
                            fake.uploads[name] = part.get_payload(decode=True)
                            return self._send(200, {"name": name, "subfolder": "", "type": "input"})
                    return self._send(400, {"error": "no image"})
                if self.path == "/prompt":
                    workflow = json.loads(body)["prompt"]
                    bad = [k for k, n in workflow.items() if n["class_type"] == "NoSuchNode"]
                    if bad:
                        error = {
                            "type": "invalid_prompt",
                            "message": "Cannot execute: node class not found.",
                        }
                        return self._send(
                            400, {"error": error, "node_errors": {bad[0]: {"errors": [error]}}}
                        )
                    fake.prompts.append(workflow)
                    number = len(fake.prompts) - 1
                    return self._send(
                        200, {"prompt_id": f"p{number}", "number": number, "node_errors": {}}
                    )
                return self._send(404, {"error": "not found"})

        return Handler


def inpaint_workflow() -> dict:
    """An API-format inpainting graph with the titles unfilter sets (as the owner exports)."""

    def node(kind: str, title: str, **inputs) -> dict:
        return {"class_type": kind, "inputs": inputs, "_meta": {"title": title}}

    return {
        "1": node("CheckpointLoaderSimple", "Load Checkpoint", ckpt_name="inpaint.safetensors"),
        "2": node("LoadImage", "unfilter image", image="placeholder.png"),
        "3": node("CLIPTextEncode", "unfilter prompt", text="", clip=["1", 1]),
        "4": node("CLIPTextEncode", "negative", text="text, watermark", clip=["1", 1]),
        "5": node(
            "InpaintModelConditioning",
            "InpaintModelConditioning",
            positive=["3", 0],
            negative=["4", 0],
            vae=["1", 2],
            pixels=["2", 0],
            mask=["2", 1],
            noise_mask=True,
        ),
        "6": node(
            "KSampler",
            "unfilter seed",
            seed=0,
            steps=20,
            cfg=7.0,
            sampler_name="euler",
            scheduler="normal",
            denoise=1.0,
            model=["1", 0],
            positive=["5", 0],
            negative=["5", 1],
            latent_image=["5", 2],
        ),
        "7": node("VAEDecode", "VAE Decode", samples=["6", 0], vae=["1", 2]),
        "8": node("SaveImage", "unfilter output", filename_prefix="unfilter", images=["7", 0]),
    }
