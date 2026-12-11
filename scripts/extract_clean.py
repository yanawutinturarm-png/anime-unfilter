"""Pick clean frames from your own anime files for the benchmark (offline, private).

    uv run python scripts/extract_clean.py "<anime folder>" [--n 300] [--out data/clean]

Random moments across all videos, skipping the first 90 s (opening), the last 150 s (ending,
credits), frames that are too dark or colourless (title cards, credits on black) and moments
within 5 s of one already chosen. Saved as 720 px PNG in data/clean/ (git-ignored).

If the local frame index exists (data/index), frames that also appear in ANOTHER episode are
skipped too: openings, endings and recaps repeat, and the time windows above miss them when an
episode starts with a cold open (12 of the first 300 Edgerunners picks were such repeats).
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np

from unfilter.io import save_png
from unfilter.search.frames import FrameError, find_videos, grab_frame, probe
from unfilter.synth.color import lum

SKIP_START, SKIP_END = 90.0, 150.0  # s: opening / ending + credits
MIN_GAP = 5.0  # s between two picks from the same video
MIN_LUMA = 0.12  # mean brightness
MIN_DETAIL = 0.04  # mean chroma or luma spread: rejects flat title cards
REPEATED = 0.95  # DINOv2 similarity to a frame of another episode = opening / ending / recap


def usable(frame: np.ndarray) -> bool:
    y = lum(frame)
    chroma = (frame.max(-1) - frame.min(-1)).mean()
    return y.mean() >= MIN_LUMA and max(chroma, y.std()) >= MIN_DETAIL


def repeated_elsewhere(frame: np.ndarray, video: Path, frame_index, model) -> bool:
    (hits,) = frame_index.search(model.embed([frame[::2, ::2]]), top_k=30)
    own = str(video.resolve())
    return any(hit.similarity >= REPEATED and hit.video != own for hit in hits)


def label(path: Path, index: int) -> str:
    match = re.search(r"(\d+)", path.stem)
    return f"ep{int(match.group(1)):02d}" if match else f"v{index:02d}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--out", type=Path, default=Path("data/clean"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    args = parser.parse_args()

    frame_index = model = None
    if (args.index_dir / "videos.json").is_file():
        from unfilter.search.embed import Embedder
        from unfilter.search.local_index import LocalIndex

        frame_index, model = LocalIndex(args.index_dir), Embedder()
        print(f"skipping shots that repeat in other episodes (index {args.index_dir})")

    videos = [(v, probe(v).duration) for v in find_videos(args.folder)]
    videos = [(v, d) for v, d in videos if d > SKIP_START + SKIP_END + MIN_GAP]
    if not videos:
        print(f"no usable videos in {args.folder}")
        return 1
    rng = np.random.default_rng(args.seed)
    weights = np.array([d - SKIP_START - SKIP_END for _, d in videos])
    chosen: dict[int, list[float]] = {}
    saved = tries = rejected = 0
    while saved < args.n and tries < args.n * 4:
        tries += 1
        index = int(rng.choice(len(videos), p=weights / weights.sum()))
        video, duration = videos[index]
        t = round(float(rng.uniform(SKIP_START, duration - SKIP_END)), 1)
        if any(abs(t - other) < MIN_GAP for other in chosen.get(index, [])):
            continue
        try:
            frame = grab_frame(video, t, height=720)
        except FrameError:
            rejected += 1
            continue
        if not usable(frame) or (
            frame_index and repeated_elsewhere(frame, video, frame_index, model)
        ):
            rejected += 1
            continue
        chosen.setdefault(index, []).append(t)
        name = f"{label(video, index)}_{int(t) // 60:02d}m{int(t) % 60:02d}s.png"
        save_png(frame, args.out / name)
        saved += 1
        if saved % 25 == 0:
            print(f"  {saved}/{args.n} saved ({rejected} rejected)", flush=True)
    print(f"saved {saved} frames to {args.out} ({rejected} rejected, {tries} tries)")
    return 0 if saved else 1


if __name__ == "__main__":
    sys.exit(main())
