"""The very frame of a video a picture was made from, near a time a search found.

Reverse search first (CLAUDE.md): that frame is the answer itself (pipeline: found_original).
The local index keeps about one frame a second, and a held drawing or a slow camera move looks
alike for seconds (sample 2: the index said 23:56, the frame is at 24:03.44), so every frame of
`around +- window` seconds is looked at:

1. frames stream from ffmpeg SCAN_HEIGHT px tall, picked by their own timestamps (select,
   showinfo). Reading starts LEAD s early: a stream saved from the web only decodes from the
   next keyframe after a seek (Edgerunners ep 6 .ts: no frame at all from -ss 1440 for 3.6 s),
   and its keyframes are 4-6 s apart;
2. the picture is placed in a frame by its edge map (match.locate) and followed from frame to
   frame by making the last frame's map exact again (match.refine, ECC: the camera pans and
   zooms); each frame's score is the correlation of the edge maps there;
3. the best CANDIDATES are read again at full size, where a light's flicker or a fraction of a
   pixel shows, and scored the same way. Ep 6: 130 frames of the same drawing around 24:03
   (a slow zoom, a flickering light); 24:03.44 came first at 360 px (0.8440, next 0.8437)
   and at full size (0.8402, next 0.8372). The best is checked with match.same_picture.
"""

import re
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from unfilter import match
from unfilter.search.frames import FrameError, _tool, output_size, probe

WINDOW = 10.0  # s looked at on each side of the time given
LEAD = 8.0  # s read before the window, so decoding has passed a keyframe when it starts
SCAN_HEIGHT = 360  # px: frames are compared this tall first
FOLLOW_STEPS = 20  # ECC steps from one frame to the next (the camera moves a little)
LOST = match.ALIGNED  # edge-map correlation under which the picture is taken as out of view
RETRY = 6  # frames between full searches while the picture is not in view
CANDIDATES = 12  # best frames of the scan read again at full size
SAME_TIME = 0.004  # s: a frame's timestamp is matched this closely when it is read again
PTS = re.compile(rb"pts_time:\s*(-?[\d.]+)")


@dataclass(frozen=True)
class Found:
    video: Path
    time: float  # s from the start of the video, as a player counts
    frame: np.ndarray  # the whole frame, full size, float32 RGB [0, 1]
    original: np.ndarray  # that frame lined up onto the picture's pixels
    correlation: float  # of the two edge maps, lined up (match.refine)
    agreement: float  # median agreement of the tiles (match.tile_agreement)
    same: bool  # match.same_picture: the very picture, not just the same scene


def clock(seconds: float) -> str:
    """24:03.44 (or 1:02:03.50)."""
    minutes, secs = divmod(max(seconds, 0.0), 60)
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}:{minutes:02d}:{secs:05.2f}" if hours else f"{minutes}:{secs:05.2f}"


def seconds_of(text: str) -> float:
    """'1443.4', '24:03.44' or '0:24:03.44' -> seconds."""
    total = 0.0
    for part in text.strip().split(":"):
        total = total * 60 + float(part)
    return total


def _read(
    video: Path, seek: float, pick: str, size: tuple[int, int] | None, use: Callable
) -> list[float]:
    """Calls use(number, uint8 RGB frame) for every frame ffmpeg's `pick` (a select expression
    in seconds after `seek`) keeps, `size` = (width, height) or the video's own; returns their
    times (s from the start of the video)."""
    info = probe(video)
    width, height = size or (info.width, info.height)
    chain = f"select='{pick}'" + (f",scale={width}:{height}:flags=area" if size else "")
    cmd = [_tool("ffmpeg"), "-hide_banner", "-loglevel", "info", "-nostdin"]
    # no accurate seek: frames from the keyframe before `seek` come out early (t < 0) and
    # `pick` drops them; showinfo logs each kept frame's own time
    cmd += ["-noaccurate_seek", "-ss", f"{seek:.3f}", "-i", str(video), "-map", "0:v:0"]
    cmd += ["-vf", f"{chain},showinfo", "-fps_mode", "passthrough"]
    cmd += ["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    log: list[bytes] = []
    reader = threading.Thread(target=lambda: log.extend(process.stderr), daemon=True)
    reader.start()  # read alongside: a full stderr pipe would stall ffmpeg
    frame_bytes, number = width * height * 3, 0
    try:
        while len(chunk := process.stdout.read(frame_bytes)) == frame_bytes:
            use(number, np.frombuffer(chunk, dtype=np.uint8).reshape(height, width, 3))
            number += 1
    except BaseException:
        process.kill()  # `use` failed: don't leave ffmpeg running
        raise
    finally:
        process.stdout.close()
        process.wait()
        reader.join()
    text = b"".join(log)
    if process.returncode != 0:
        detail = text.decode(errors="replace").strip()[-300:]
        raise FrameError(f"ffmpeg failed on {video.name}: {detail}")
    times = [seek + float(value) for value in PTS.findall(text)]
    if len(times) != number:
        raise FrameError(f"{video.name}: {number} frames but {len(times)} timestamps")
    return times


def _pixels(kx: float, ky: float) -> np.ndarray:
    """3 x 3 map of a pixel position to the same point in a copy kx (ky) times as wide (tall)."""
    return np.array([[kx, 0, 0.5 * kx - 0.5], [0, ky, 0.5 * ky - 0.5], [0, 0, 1]])


class _Follower:
    """Keeps the picture placed in frame after frame: the last frame's map made exact again
    (match.refine: the camera pans and zooms a little a frame), or a full search
    (match.locate) when the picture is lost."""

    def __init__(self, img: np.ndarray):
        self.img = img
        self.small: np.ndarray | None = None  # the picture as big as its footprint in a frame
        self.mapping: np.ndarray | None = None  # self.small's pixels -> frame pixels
        self.wait = 0

    def place(self, frame: np.ndarray) -> tuple[float, np.ndarray] | None:
        """(edge-map correlation with the picture, the map that placed it), or None when it
        was not found."""
        if self.mapping is not None:
            mapping, cc = match.refine(frame, self.small, self.mapping, FOLLOW_STEPS)
            if cc >= LOST:
                self.mapping = mapping
                return cc, mapping
            self.mapping = None
        if self.wait > 0:  # lost a moment ago: a full search every RETRY frames is enough
            self.wait -= 1
            return None
        _, box = match.locate(frame, self.img)
        if box is None:
            self.wait = RETRY
            return None
        if self.small is None:
            self.small = cv2.resize(self.img, box[2:], interpolation=cv2.INTER_AREA)
        mapping, cc = match.refine(frame, self.small, match.box_map(box, self.small.shape))
        self.mapping, self.wait = (mapping, 0) if cc >= LOST else (None, RETRY)
        return (cc, mapping) if cc >= LOST else None


def _scan(
    video: Path, img: np.ndarray, start: float, end: float
) -> list[tuple[float, float, np.ndarray]]:
    """(time, edge-map correlation, map from img's pixels to the full-size frame's) for every
    frame from `start` to `end` s in which the picture was placed."""
    info = probe(video)
    size = (info.width, info.height)
    if info.height > SCAN_HEIGHT:
        size = output_size(info.width, info.height, SCAN_HEIGHT)
    follower, placed = _Follower(img), {}

    def use(number: int, frame: np.ndarray) -> None:
        found = follower.place(frame * np.float32(1 / 255))
        if found is not None:
            placed[number] = found

    seek = max(start - LEAD, 0.0)
    pick = f"between(t,{start - seek:.4f},{end - seek:.4f})"
    times = _read(video, seek, pick, None if size == (info.width, info.height) else size, use)
    if not placed:
        return []
    # img's pixels -> follower.small's -> the scanned frame's -> the full-size frame's
    small = follower.small.shape
    inner = _pixels(small[1] / img.shape[1], small[0] / img.shape[0])
    outer = _pixels(info.width / size[0], info.height / size[1])
    return [
        (times[number], cc, (outer @ np.vstack([mapping, [0, 0, 1]]) @ inner)[:2])
        for number, (cc, mapping) in placed.items()
    ]


def find(img: np.ndarray, video: str | Path, around: float, window: float = WINDOW) -> Found | None:
    """The frame of `video` within `around +- window` s that `img` (an edit of it: recoloured,
    cropped, grainy) lines up with best, `same` telling whether it is the very picture; None
    when the picture is in none of them."""
    video, img = Path(video), np.asarray(img, dtype=np.float32)
    start, end = max(around - window, 0.0), around + window
    best = sorted(_scan(video, img, start, end), key=lambda row: -row[1])[:CANDIDATES]
    if not best:
        return None
    seek = max(min(time for time, _, _ in best) - LEAD, 0.0)
    pick = "+".join(f"lt(abs(t-{time - seek:.4f}),{SAME_TIME})" for time, _, _ in best)
    frames: list[np.ndarray] = []  # CANDIDATES full-size uint8 frames: under 100 MB
    times = _read(video, seek, pick, None, lambda number, frame: frames.append(frame))
    answer = (-2.0, 0.0, None, None)
    for time, frame in zip(times, frames, strict=True):
        frame = frame * np.float32(1 / 255)
        start_map = min(best, key=lambda row: abs(row[0] - time))[2]
        mapping, cc = match.refine(frame, img, start_map)
        if cc < LOST:  # the scan's map was off here: search afresh
            mapping, cc = match.align(frame, img)
            if mapping is None:
                continue
        if cc > answer[0]:
            answer = (cc, time, frame, mapping)
    cc, time, frame, mapping = answer
    if frame is None:
        return None
    original = match.warp(frame, mapping, img.shape)
    median = float(np.median(match.tile_agreement(original, img)))
    return Found(video, time, frame, original, cc, median, match.same_picture(original, img))
