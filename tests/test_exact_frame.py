"""search/exact_frame: the very frame a picture was made from, near a time the index found."""

import numpy as np
import pytest
from conftest import needs_ffmpeg, write_test_video

from unfilter.synth.filters import blend_overlay, grain
from unfilter.synth.samples import anime_test_image

FRAMES = 12  # one frame a second (write_test_video at fps=1): frame k is at k s


def moving_scene(k: int) -> np.ndarray:
    """uint8 frame k: a fixed drawing with a black bar that moves 9 px a frame."""
    frame = anime_test_image(144, 256, 4).copy()
    frame[30:110, 20 + 9 * k : 34 + 9 * k] = 0.05
    return (frame * 255).astype(np.uint8)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("exact") / "scene.mp4"
    return write_test_video(path, [moving_scene(k) for k in range(FRAMES)], fps=1)


def edit_of(k: int) -> np.ndarray:
    """A recoloured, grainy, enlarged crop of frame k (as a fan edit is of its frame)."""
    import cv2

    crop = moving_scene(k)[10:130, 40:200].astype(np.float32) / 255
    big = np.clip(cv2.resize(crop, (240, 180), interpolation=cv2.INTER_CUBIC), 0, 1)
    params = {"mode": "multiply", "color": [0.45, 0.1, 0.13], "opacity": 0.6}
    img = blend_overlay.apply(big, None, **params, box=[0.0, 0.0, 0.5, 1.0]).img
    return grain.apply(img, None, sigma=0.02, mono=False, noise_seed=1).img


@needs_ffmpeg
def test_the_very_frame_is_found_near_the_time_given(video):
    from unfilter.search.exact_frame import find

    found = find(edit_of(7), video, around=5.0, window=4.0)
    assert found is not None and found.same
    assert abs(found.time - 7.0) < 0.5
    assert found.original.shape == edit_of(7).shape


@needs_ffmpeg
def test_a_picture_not_in_the_video_is_not_found(video):
    from unfilter.search.exact_frame import find

    other = anime_test_image(180, 240, 77)
    found = find(other, video, around=5.0, window=4.0)
    assert found is None or not found.same
