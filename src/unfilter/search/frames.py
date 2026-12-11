"""Sample frames from anime video files with ffmpeg (NVIDIA hardware decoding when it works).

Used to build the local frame index from videos the owner has on this PC. Frames are only
held in memory; nothing is written to disk here.
"""

import json
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

VIDEO_EXTENSIONS = frozenset({".mkv", ".mp4", ".avi", ".webm", ".mov", ".m4v", ".ts", ".wmv"})


class FrameError(RuntimeError):
    """ffmpeg / ffprobe is missing or could not read the video."""


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    duration: float  # seconds
    width: int
    height: int


def _tool(name: str) -> str:
    exe = shutil.which(name)
    if exe is None:
        raise FrameError(f"{name} not found on PATH (install with: winget install Gyan.FFmpeg)")
    return exe


def find_videos(folder: str | Path) -> list[Path]:
    """Every video file under `folder` (recursive), in a stable order."""
    folder = Path(folder)
    videos = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
    return sorted(videos, key=lambda p: p.relative_to(folder).as_posix().lower())


def probe(path: str | Path) -> VideoInfo:
    cmd = [_tool("ffprobe"), "-v", "error", "-select_streams", "v:0"]
    cmd += ["-show_entries", "stream=width,height:format=duration", "-of", "json", str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        data = json.loads(result.stdout)
        stream = data["streams"][0]
        duration = float(data.get("format", {}).get("duration") or 0.0)
        return VideoInfo(Path(path), duration, int(stream["width"]), int(stream["height"]))
    except (ValueError, KeyError, IndexError) as exc:
        detail = result.stderr.strip() or "no video stream"
        raise FrameError(f"cannot read {Path(path).name}: {detail}") from exc


def _even(value: float) -> int:
    return max(2, int(value / 2 + 0.5) * 2)  # most codecs/filters want even sizes


def output_size(width: int, height: int, target_height: int) -> tuple[int, int]:
    """(width, height) scaled to `target_height`, aspect kept, both even."""
    out_h = _even(target_height + target_height % 2)
    return _even(width * out_h / height), out_h


def _ffmpeg_frames(path, fps, size, hwaccel) -> Iterator[tuple[float, np.ndarray]]:
    width, height = size
    cmd = [_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin"]
    if hwaccel:
        cmd += ["-hwaccel", hwaccel]
    cmd += ["-i", str(path), "-map", "0:v:0"]
    # fps=N keeps the frame nearest to every 1/N s tick; area scaling = clean downsizing.
    cmd += ["-vf", f"fps={fps},scale={width}:{height}:flags=area"]
    cmd += ["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    frame_bytes = width * height * 3
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    index = 0
    try:
        while len(chunk := process.stdout.read(frame_bytes)) == frame_bytes:
            frame = np.frombuffer(chunk, dtype=np.uint8).reshape(height, width, 3)
            yield index / fps, frame.astype(np.float32) / 255.0
            index += 1
    finally:
        if process.poll() is None:
            process.kill()  # the caller stopped early
        process.stdout.close()
        stderr = process.stderr.read().decode(errors="replace").strip()
        process.stderr.close()
        process.wait()
    if process.returncode != 0:
        raise FrameError(f"ffmpeg failed on {Path(path).name}: {stderr[-300:]}")


def sample_frames(
    path: str | Path, *, fps: float = 1.0, height: int = 224, hwaccel: str | None = "cuda"
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (seconds, float32 RGB [0, 1] frame `height` px tall) every 1/fps seconds.

    Tries hardware decoding first; if it fails before the first frame, retries on the CPU.
    """
    info = probe(path)
    size = output_size(info.width, info.height, height)
    for accel in [hwaccel, None] if hwaccel else [None]:
        produced = 0
        try:
            for item in _ffmpeg_frames(path, fps, size, accel):
                produced += 1
                yield item
            return
        except FrameError:
            if produced or accel is None:
                raise


def grab_frame(path: str | Path, seconds: float, height: int | None = None) -> np.ndarray:
    """One frame at `seconds` as float32 RGB [0, 1] (for showing a match next to the query)."""
    cmd = [_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin"]
    cmd += ["-ss", f"{max(seconds, 0.0):.3f}", "-i", str(path), "-map", "0:v:0", "-frames:v", "1"]
    if height:
        cmd += ["-vf", f"scale=-2:{height}"]
    cmd += ["-f", "image2pipe", "-c:v", "png", "pipe:1"]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0 or not result.stdout:
        detail = result.stderr.decode(errors="replace").strip()
        raise FrameError(f"cannot grab {seconds:.1f}s from {Path(path).name}: {detail[-300:]}")
    with Image.open(BytesIO(result.stdout)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
