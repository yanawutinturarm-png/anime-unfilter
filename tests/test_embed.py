"""DINOv2 embedder. CPU tests check preprocessing; GPU tests need `unfilter fetch-model` once."""

import socket

import numpy as np
import pytest

from unfilter.search import embed


def varied_image(seed: int, size: int = 224) -> np.ndarray:
    """Synthetic 'frame': random gradient + random flat shapes; each seed looks different."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    phases, freqs = rng.uniform(0, 6.3, 3), rng.uniform(0.5, 3, 3)
    img = np.stack(
        [
            0.5 + 0.35 * np.sin(f * 6.3 * (xx + yy * k) + p)
            for f, p, k in zip(freqs, phases, rng.uniform(-1, 1, 3), strict=True)
        ],
        -1,
    )
    for _ in range(8):
        y0, x0 = rng.integers(0, size - 40, 2)
        h, w = rng.integers(20, 90, 2)
        img[y0 : y0 + h, x0 : x0 + w] = rng.uniform(0.05, 0.95, 3)
    return img.astype(np.float32)


def test_model_input_is_224_square_in_0_1():
    x = embed.to_model_input(np.full((224, 398, 3), 0.5, dtype=np.float32))
    assert x.shape == (embed.INPUT_SIZE, embed.INPUT_SIZE, 3)
    assert x.dtype == np.float32
    assert np.allclose(x, 128 / 255, atol=1 / 255)


def test_missing_weights_say_how_to_fetch(monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hub, "try_to_load_from_cache", lambda *args, **kwargs: None)
    with pytest.raises(embed.ModelMissing, match="unfilter fetch-model"):
        embed.local_weights()


@pytest.fixture(scope="module")
def embedder():
    try:
        return embed.Embedder()
    except embed.ModelMissing as exc:
        pytest.skip(str(exc))


@pytest.mark.gpu
def test_vectors_are_unit_length(embedder):
    vectors = embedder.embed([varied_image(s) for s in range(3)])
    assert vectors.shape == (3, embed.EMBED_DIM)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)


@pytest.mark.gpu
def test_filtered_copy_finds_its_original(embedder):
    """Only tint and crop here. These synthetic shapes look alike to DINOv2 (0.86-0.97 to each
    other), so grayscale / noise cannot be judged on them: when the colors go, nothing is left
    to tell them apart. Those edits are measured on real frames by scripts/eval_local_index.py.
    """
    library = embedder.embed([varied_image(s) for s in range(12)])
    original = varied_image(0)
    edits = {
        "tint": original * np.array([1.0, 0.55, 0.4], dtype=np.float32),
        "crop_85": original[17:207, 17:207],
    }
    queries = embedder.embed([e.astype(np.float32) for e in edits.values()])
    best = (queries @ library.T).argmax(axis=1)
    assert dict(zip(edits, best.tolist(), strict=True)) == {name: 0 for name in edits}


@pytest.mark.gpu
def test_loading_the_model_never_uses_the_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the embedder tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    try:
        embed.Embedder()
    except embed.ModelMissing as exc:
        pytest.skip(str(exc))
