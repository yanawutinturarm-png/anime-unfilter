"""Shared pytest setup. Tests marked `@pytest.mark.gpu` are skipped unless `--gpu` is passed."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "fixtures"
needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg"
)


def write_test_video(path: Path, seconds: list[np.ndarray], fps: int = 4) -> Path:
    """Encode a small H.264 video: second k shows the uint8 RGB image seconds[k] (even size)."""
    height, width = seconds[0].shape[:2]
    frames = b"".join(image.tobytes() for image in seconds for _ in range(fps))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    cmd += ["-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "10", str(path)]
    subprocess.run(cmd, input=frames, check=True)
    return path


# The synthetic test picture lives in the package so scripts can use it too.
from unfilter.synth.samples import clean_test_image as make_clean_image  # noqa: E402,F401


class FakeEmbedder:
    """'Vector' = the image shrunk to 4x4, mean removed, unit length. Similar pictures, similar
    vectors; enough to test the local-index plumbing without DINOv2 or a GPU."""

    dim = 48

    def __init__(self):
        self.images = 0

    def embed(self, images):
        from PIL import Image

        from unfilter.io import to_uint8

        self.images += len(images)
        out = []
        for img in images:
            small = Image.fromarray(to_uint8(img)).resize((4, 4), Image.Resampling.BILINEAR)
            v = np.asarray(small, dtype=np.float32).ravel()
            v -= v.mean()
            out.append(v / (np.linalg.norm(v) or 1.0))
        return np.array(out, dtype=np.float32).reshape(len(images), self.dim)


VIDEO_W, VIDEO_H = 128, 72  # 16:9 like anime


def pattern(seed: int) -> np.ndarray:
    """uint8 'frame': a 4x4 grid of random colors blown up to 128x72. One per second."""
    from PIL import Image

    grid = np.random.default_rng(seed).integers(20, 236, size=(4, 4, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(grid).resize((VIDEO_W, VIDEO_H), Image.Resampling.NEAREST))


# Six seconds of "anime"; seconds 2 and 3 are the same drawing (a held frame).
SHOW_SECONDS = [pattern(0), pattern(1), pattern(2), pattern(2), pattern(3), pattern(4)]


@pytest.fixture
def anime_dir(tmp_path):
    """A folder with one tiny synthetic episode, 'show - 01.mp4'."""
    folder = tmp_path / "anime"
    folder.mkdir()
    write_test_video(folder / "show - 01.mp4", SHOW_SECONDS)
    return folder


def pytest_addoption(parser):
    parser.addoption("--gpu", action="store_true", help="also run tests marked @pytest.mark.gpu")


@pytest.fixture(autouse=True)
def _no_learned_models_outside_gpu_tests(request, monkeypatch):
    """Only GPU tests may use the learned denoiser: the rest stay the same on any PC."""
    if "gpu" not in request.keywords:
        monkeypatch.setenv("UNFILTER_LEARNED", "off")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--gpu"):
        return
    # Skip (not deselect) so GPU tests still show up as "s" in the summary.
    skip_gpu = pytest.mark.skip(reason="GPU test: run with `uv run pytest --gpu`")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)


@pytest.fixture
def fixture_json():
    """Load a recorded/fake API response: fixture_json("search/tracemoe_me.json")."""

    def load(name: str) -> dict:
        return json.loads((FIXTURES / name).read_text(encoding="utf-8"))

    return load
