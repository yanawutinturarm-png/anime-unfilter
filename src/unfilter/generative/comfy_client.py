"""The only way to talk to the ComfyUI server at http://127.0.0.1:8188 (UNFILTER_COMFY_URL).

ComfyUI runs as a separate server in its own environment (CLAUDE.md). A workflow is the
owner's own graph, exported with "Export (API)" (one JSON object per node: class_type, inputs,
_meta.title). unfilter only touches the nodes whose TITLE it knows:

    unfilter image   LoadImage: gets the picture to repaint, uploaded as RGBA PNG whose
                     transparent pixels are the part to repaint (ComfyUI's LoadImage turns
                     transparency into its MASK output, as its own mask editor does). The
                     title may end in the size (px) the model works at: "unfilter image 256"
                     for LaMa, 512 for SD1.5 (also the size without a number), 768 for Qwen,
                     1024 for SDXL / FLUX; generative/fill sends crops of that size. After it
                     may come "cut", for a model that only fills from the surroundings
                     ("unfilter image 256 cut"): generative/fill may then cut a long hole up.
    unfilter output  SaveImage: the picture unfilter downloads
    unfilter prompt  (optional) the positive prompt: its "text" (CLIPTextEncode) or "prompt". What
                     is typed there stays unless the owner gives a prompt (generative/fill)
    unfilter seed    (optional) the sampler: its "seed" (KSampler) or "noise_seed"

run(): upload -> patch -> POST /prompt -> poll GET /history/<id> -> GET /view. Everything that
goes wrong comes back as a ComfyError that says what to do (start the server, re-export, ...).
"""

import io
import json
import os
import re
import time
import uuid
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from unfilter.io import to_uint8

DEFAULT_URL = "http://127.0.0.1:8188"  # UNFILTER_COMFY_URL overrides it
IMAGE, OUTPUT, PROMPT, SEED = (
    "unfilter image",
    "unfilter output",
    "unfilter prompt",
    "unfilter seed",
)
PROMPT_KEYS, SEED_KEYS = ("text", "prompt"), ("seed", "noise_seed")
DEFAULT_SIZE = 512  # px a model works at when the image title names none (SD1.5's size)
SIZES = range(64, 4097)  # sizes a title may name


class ComfyError(RuntimeError):
    """ComfyUI could not do the job; the message says why and what to do."""


def load_workflow(path: str | Path) -> dict:
    """An API-format workflow from a JSON file (the editor's own save format is refused)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ComfyError(f"cannot read the workflow {path}: {exc}") from exc
    api = (
        isinstance(data, dict)
        and data
        and all(isinstance(node, dict) and "class_type" in node for node in data.values())
    )
    if not api:
        raise ComfyError(
            f"{Path(path).name} is not in API format: in ComfyUI open it, then Workflow > "
            "Export (API), and use that file"
        )
    working_size(data)  # a size in the image title must be one a model can work at
    return data


def _title(node: dict) -> str:
    """The node's title, lower case, single spaces (it is typed by hand in ComfyUI)."""
    return " ".join(node.get("_meta", {}).get("title", "").lower().split())


def _titled(workflow: dict, title: str) -> list[str]:
    """The nodes with this title (the image node's may end in a size and "cut")."""
    extras = r"( \d+)?( cut)?" if title == IMAGE else ""
    return [k for k, n in workflow.items() if re.fullmatch(re.escape(title) + extras, _title(n))]


def working_size(workflow: dict) -> int:
    """The size (px) the workflow's model works at: the number its image title ends in, or
    DEFAULT_SIZE."""
    for key in _titled(workflow, IMAGE):
        number = re.search(r"\d+", _title(workflow[key]))
        if number:
            if int(number.group()) not in SIZES:
                raise ComfyError(
                    f"'{_title(workflow[key])}': a model works at {SIZES[0]} to {SIZES[-1]} px, "
                    "e.g. 'unfilter image 512'"
                )
            return int(number.group())
    return DEFAULT_SIZE


def cuts_holes(workflow: dict) -> bool:
    """Whether the image title ends in "cut": the model only fills from the surroundings."""
    return any(_title(workflow[key]).endswith(" cut") for key in _titled(workflow, IMAGE))


def own_prompt(workflow: dict) -> str:
    """The text typed in the node titled for the prompt; "" if there is none or it is linked."""
    for key in _titled(workflow, PROMPT):
        for name in PROMPT_KEYS:
            text = workflow[key]["inputs"].get(name)
            if isinstance(text, str):
                return text
    return ""


def _patch(workflow: dict, image_name: str, prompt: str | None, seed: int | None) -> dict:
    """A copy of the workflow with unfilter's inputs set on the nodes titled for them."""
    missing = [t for t in (IMAGE, OUTPUT) if not _titled(workflow, t)]
    if missing:
        raise ComfyError(
            f"the workflow has no node titled {' / '.join(repr(t) for t in missing)}: in ComfyUI "
            "right-click the LoadImage node > Title > 'unfilter image', the SaveImage node > "
            "'unfilter output', then Export (API) again"
        )
    patched = json.loads(json.dumps(workflow))
    for key in _titled(patched, IMAGE):
        patched[key]["inputs"]["image"] = image_name
    for title, value, keys in ((PROMPT, prompt, PROMPT_KEYS), (SEED, seed, SEED_KEYS)):
        if value is None:
            continue
        for key in _titled(patched, title):
            inputs = patched[key]["inputs"]
            name = next((k for k in keys if k in inputs), keys[0])
            inputs[name] = value
    return patched


def _rgba(img: np.ndarray, mask: np.ndarray) -> bytes:
    """PNG bytes: the picture, transparent where it is to be repainted."""
    alpha = np.where(mask, 0, 255).astype(np.uint8)
    rgba = np.dstack([to_uint8(img), alpha])
    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, "PNG")
    return buffer.getvalue()


class ComfyClient:
    def __init__(self, url: str | None = None, timeout: float = 900.0, poll: float = 0.2):
        url = url or os.environ.get("UNFILTER_COMFY_URL") or DEFAULT_URL
        self.url, self.timeout, self.poll = url.rstrip("/"), timeout, poll
        self._http = httpx.Client(timeout=60.0)  # a new one per request costs 200 ms (TLS context)

    def _call(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            response = self._http.request(method, self.url + path, **kwargs)
        except httpx.ConnectError as exc:
            raise ComfyError(
                f"ComfyUI is not running at {self.url}: start it (run_comfyui.bat), then try again"
            ) from exc
        except httpx.HTTPError as exc:
            raise ComfyError(f"ComfyUI at {self.url} did not answer: {exc}") from exc
        return response

    def is_running(self) -> bool:
        """Whether ComfyUI answers at self.url, within a few seconds. Never raises."""
        try:
            return self._call("GET", "/system_stats", timeout=3.0).status_code == 200
        except ComfyError:
            return False

    def _queue(self, workflow: dict) -> str:
        body = {"prompt": workflow, "client_id": uuid.uuid4().hex}
        response = self._call("POST", "/prompt", json=body)
        if response.status_code != 200:
            try:
                detail = response.json()
                message = detail.get("error", {}).get("message", "")
                nodes = ", ".join(detail.get("node_errors", {})) or "-"
            except ValueError:
                message, nodes = response.text[:300], "-"
            raise ComfyError(f"ComfyUI refused the workflow: {message} (nodes: {nodes})")
        return response.json()["prompt_id"]

    def _wait(self, prompt_id: str) -> dict:
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            entry = self._call("GET", f"/history/{prompt_id}").json().get(prompt_id)
            if entry:
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    said = [
                        m[1].get("exception_message", "")
                        for m in status.get("messages", [])
                        if m and m[0] == "execution_error"
                    ]
                    raise ComfyError(f"ComfyUI failed: {'; '.join(said) or status}")
                if status.get("completed", True) and entry.get("outputs"):
                    return entry["outputs"]
            time.sleep(self.poll)
        raise ComfyError(f"no result from ComfyUI after {self.timeout:.0f} s")

    def run(
        self,
        workflow: dict,
        img: np.ndarray,
        mask: np.ndarray,
        prompt: str | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """The workflow's output picture for img with `mask` (True = repaint), float32 RGB."""
        self._call("GET", "/system_stats")  # a clear error before anything is uploaded
        name = f"unfilter_{uuid.uuid4().hex[:12]}.png"
        files = {"image": (name, _rgba(img, mask), "image/png")}
        uploaded = self._call("POST", "/upload/image", files=files, data={"overwrite": "true"})
        if uploaded.status_code != 200:
            raise ComfyError(f"ComfyUI refused the upload: {uploaded.text[:300]}")
        info = uploaded.json()
        server_name = (
            f"{info['subfolder']}/{info['name']}" if info.get("subfolder") else info["name"]
        )
        patched = _patch(workflow, server_name, prompt, seed)
        outputs = self._wait(self._queue(patched))
        for key in _titled(patched, OUTPUT):
            for image in outputs.get(key, {}).get("images", []):
                params = {k: image.get(k, "") for k in ("filename", "subfolder", "type")}
                data = self._call("GET", "/view", params=params).content
                with Image.open(io.BytesIO(data)) as result:
                    return np.asarray(result.convert("RGB"), dtype=np.float32) / 255.0
        raise ComfyError("the workflow ran but its 'unfilter output' node saved no image")
