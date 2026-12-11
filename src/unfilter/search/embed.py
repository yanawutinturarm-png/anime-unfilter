"""DINOv2-small image vectors for the local frame index (timm, Apache-2.0 weights).

DINOv2 was trained to recognise the same picture under crops, color jitter and grayscale, so
two edits of one anime frame land close together. Weights are downloaded only by
`unfilter fetch-model`; loading always reads the local file, never the network.
"""

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from unfilter.io import to_uint8

HF_REPO = "timm/vit_small_patch14_dinov2.lvd142m"
WEIGHTS_FILE = "model.safetensors"
MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
INPUT_SIZE = 224  # 16 x 16 patches of 14 px
EMBED_DIM = 384
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ModelMissing(RuntimeError):
    """The DINOv2 weights are not on this PC yet."""


def local_weights() -> Path:
    """Path of the cached weights. Never downloads."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(HF_REPO, WEIGHTS_FILE)
    if isinstance(path, str):
        return Path(path)
    raise ModelMissing(
        "DINOv2 weights are not on this PC yet: run `uv run unfilter fetch-model` once "
        "(downloads ~90 MB; the only online step of the local index)."
    )


def fetch_model() -> Path:
    """Download the weights into the Hugging Face cache (online, one time)."""
    # Windows without Developer Mode has no symlinks; the cache still works, just say less.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(HF_REPO, WEIGHTS_FILE))


def to_model_input(img: np.ndarray) -> np.ndarray:
    """Any-size float RGB [0, 1] -> 224 x 224 float32 [0, 1]. Squashing is fine: index and
    query views are squashed the same way."""
    im = Image.fromarray(to_uint8(img), "RGB")
    im = im.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC)
    return np.asarray(im, dtype=np.float32) / 255.0


class Embedder:
    """Turns images into unit-length 384-number vectors; cosine similarity = dot product."""

    dim = EMBED_DIM

    def __init__(self, device: str | None = None, batch_size: int = 128):
        import timm
        import torch

        weights = local_weights()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        model = timm.create_model(
            MODEL_NAME,
            pretrained=True,
            pretrained_cfg_overlay={"file": str(weights)},  # local file only
            num_classes=0,  # no classifier head: return the image vector itself
            img_size=INPUT_SIZE,  # weights are for 518 px; timm resizes position embeddings
        )
        self.model = model.eval().to(self.device)
        shape = (1, 3, 1, 1)
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(shape)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(shape)

    def embed(self, images: Sequence[np.ndarray]) -> np.ndarray:
        import torch

        out = []
        for start in range(0, len(images), self.batch_size):
            batch = np.stack(
                [to_model_input(img) for img in images[start : start + self.batch_size]]
            )
            x = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2)
            x = (x - self.mean) / self.std
            with (
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"),
            ):
                features = self.model(x).float()
            out.append(torch.nn.functional.normalize(features, dim=1).cpu().numpy())
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)
