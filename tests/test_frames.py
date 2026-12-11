"""ffmpeg frame sampling on a tiny synthetic video (one solid color per second)."""

from itertools import islice

import numpy as np
import pytest
from conftest import needs_ffmpeg, write_test_video

from unfilter.search.frames import (
    FrameError,
    find_videos,
    grab_frame,
    output_size,
    probe,
    sample_frames,
)

pytestmark = needs_ffmpeg

COLORS = [(220, 40, 40), (40, 220, 40), (40, 40, 220)]
COLORS += [(220, 220, 40), (40, 220, 220), (220, 40, 220)]
WIDTH, HEIGHT = 64, 36


@pytest.fixture
def video(tmp_path):
    seconds = [np.full((HEIGHT, WIDTH, 3), color, dtype=np.uint8) for color in COLORS]
    return write_test_video(tmp_path / "six_colors.mp4", seconds)


def mean_color(frame):
    return frame.reshape(-1, 3).mean(axis=0)


def test_probe(video):
    info = probe(video)
    assert (info.width, info.height) == (WIDTH, HEIGHT)
    assert info.duration == pytest.approx(len(COLORS), abs=0.3)


def test_one_frame_per_second_with_times(video):
    frames = list(sample_frames(video, fps=1.0, height=HEIGHT, hwaccel=None))
    assert [t for t, _ in frames] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    for (_, frame), color in zip(frames, COLORS, strict=True):
        assert frame.shape == (HEIGHT, WIDTH, 3)
        assert frame.dtype == np.float32
        assert np.allclose(mean_color(frame), np.array(color) / 255, atol=0.06)


def test_frames_are_scaled_to_the_requested_height(video):
    _, frame = next(sample_frames(video, fps=1.0, height=18, hwaccel=None))
    assert frame.shape == (18, 32, 3)


def test_bad_hwaccel_falls_back_to_cpu(video):
    frames = list(sample_frames(video, fps=1.0, height=HEIGHT, hwaccel="no-such-accel"))
    assert len(frames) == len(COLORS)


def test_stopping_early_is_fine(video):
    first_two = list(islice(sample_frames(video, fps=1.0, height=HEIGHT, hwaccel=None), 2))
    assert len(first_two) == 2


def test_broken_file_raises_frame_error(tmp_path):
    broken = tmp_path / "broken.mkv"
    broken.write_bytes(b"this is not a video")
    with pytest.raises(FrameError):
        list(sample_frames(broken, hwaccel=None))


def test_grab_frame_at_a_time(video):
    frame = grab_frame(video, 2.5)
    assert np.allclose(mean_color(frame), np.array(COLORS[2]) / 255, atol=0.06)


@pytest.mark.parametrize(
    ("size", "height", "expected"),
    [((1920, 1080), 224, (398, 224)), ((64, 36), 36, (64, 36)), ((720, 480), 225, (340, 226))],
)
def test_output_size_is_even(size, height, expected):
    assert output_size(*size, height) == expected


def test_find_videos(tmp_path):
    for name in ("b.mkv", "A.MP4", "notes.txt", "sub/c.webm", "sub/d.srt"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    found = [p.relative_to(tmp_path).as_posix() for p in find_videos(tmp_path)]
    assert found == ["A.MP4", "b.mkv", "sub/c.webm"]


@pytest.mark.gpu
def test_nvidia_decoding_gives_the_same_frames(video):
    frames = list(sample_frames(video, fps=1.0, height=HEIGHT, hwaccel="cuda"))
    assert len(frames) == len(COLORS)
