"""Local frame index: "your own trace.moe" built from anime files on this PC.

For every video: one frame per second -> drop held frames (anime holds poses for seconds)
-> one DINOv2 vector per view (whole frame + left / center / right squares, because Pinterest
edits are often square crops). Only vectors, file paths and times are stored, never pictures.
Search = cosine similarity of the query vectors against every stored vector.
"""

import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import numpy as np

from unfilter.search.frames import sample_frames
from unfilter.search.tracemoe import format_time

DEFAULT_INDEX_DIR = Path("data/index")
INDEX_FPS = 1.0
FRAME_HEIGHT = 224  # DINOv2 looks at 224 px anyway
HELD_FRAME_DIFF = 0.015  # mean |pixel change| below this = same drawing as the last kept frame
BATCH_FRAMES = 64
VIEWS = ("full", "left", "center", "right")
# Same file and this close = the same source for the credit (anime shots last seconds).
SAME_SOURCE_SECONDS = 10.0
# FOUND rule, calibrated by scripts/eval_local_index.py on 1392 edited real frames
# (docs/decisions.md, ADR-003). Similarity alone cannot separate right from wrong: DINOv2
# scores many unrelated anime frames 0.8-0.9. What separates them is the MARGIN: how far the
# best scene beats the best scene from any other place. FOUND = >= 99% right in the eval;
# PROBABLE = ~93% right, shown with a side-by-side image to check by eye.
LOCAL_FOUND_SIMILARITY = 0.84
LOCAL_FOUND_MARGIN = 0.08
LOCAL_PROBABLE_MARGIN = 0.03


class Embeds(Protocol):
    dim: int

    def embed(self, images: Sequence[np.ndarray]) -> np.ndarray: ...


@dataclass(frozen=True)
class LocalHit:
    video: str
    time: float  # seconds
    view: str  # which part of the frame matched
    similarity: float  # cosine, 1.0 = identical vector
    margin: float = 0.0  # lead over the best other place; set by with_margins()

    @property
    def tier(self) -> str:
        if self.similarity >= LOCAL_FOUND_SIMILARITY and self.margin >= LOCAL_FOUND_MARGIN:
            return "found"
        return "probable" if self.margin >= LOCAL_PROBABLE_MARGIN else "low"

    @property
    def found(self) -> bool:
        return self.tier == "found"

    def credit(self) -> str:
        return (
            f"{Path(self.video).name} at {format_time(self.time)} (local file {self.video}), "
            f"found in the local index, similarity {self.similarity:.1%}"
        )


def _same_place(a: LocalHit, b: LocalHit) -> bool:
    return a.video == b.video and abs(a.time - b.time) <= SAME_SOURCE_SECONDS


def with_margins(hits: Sequence[LocalHit]) -> list[LocalHit]:
    """Each hit's lead over the best hit from a DIFFERENT place (other file, or more than
    SAME_SOURCE_SECONDS away). A hit with no rival keeps its own similarity as margin."""
    out = []
    for hit in hits:
        rivals = [other.similarity for other in hits if not _same_place(hit, other)]
        out.append(replace(hit, margin=hit.similarity - max(rivals, default=0.0)))
    return out


@dataclass(frozen=True)
class IndexStats:
    frames: int  # frames sampled
    kept: int  # after dropping held frames
    vectors: int  # kept x views
    seconds: float  # wall time


def frame_views(frame: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """The whole frame, plus left / center / right squares when the frame is landscape."""
    height, width = frame.shape[:2]
    views = [("full", frame)]
    if width > height * 1.15:
        for name, x0 in (("left", 0), ("center", (width - height) // 2), ("right", width - height)):
            views.append((name, frame[:, x0 : x0 + height]))
    return views


class LocalIndex:
    """data/index/videos.json (what is indexed) + shards/<id>.npz (vectors, times, views)."""

    def __init__(self, root: str | Path = DEFAULT_INDEX_DIR):
        self.root = Path(root)
        self._registry_path = self.root / "videos.json"
        try:
            self.videos: dict[str, dict] = json.loads(
                self._registry_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            self.videos = {}
        self._loaded = None

    @staticmethod
    def _key(path: str | Path) -> str:
        return str(Path(path).resolve())

    def _shard(self, video_id: int) -> Path:
        return self.root / "shards" / f"{video_id:05d}.npz"

    def exists(self) -> bool:
        return bool(self.videos)

    def is_current(self, path: str | Path) -> bool:
        """Indexed already, and the file has not changed since (same size and mtime)."""
        entry = self.videos.get(self._key(path))
        if entry is None or not self._shard(entry["id"]).is_file():
            return False
        stat = Path(path).stat()
        return entry["size"] == stat.st_size and entry["mtime"] == stat.st_mtime

    def add_video(
        self,
        path: str | Path,
        embedder: Embeds,
        *,
        fps: float = INDEX_FPS,
        on_progress: Callable[[float], None] = lambda seconds: None,
    ) -> IndexStats:
        """(Re)index one video. Saved immediately, so an interrupted run loses at most one."""
        start = time.perf_counter()
        key = self._key(path)
        existing = self.videos.get(key)
        video_id = (
            existing["id"]
            if existing
            else max((v["id"] for v in self.videos.values()), default=-1) + 1
        )
        vectors, times, views = [], [], []
        pending: list[tuple[float, np.ndarray]] = []
        frames = kept = 0
        last = None

        def flush() -> None:
            images, meta = [], []
            for t, frame in pending:
                for name, image in frame_views(frame):
                    images.append(image)
                    meta.append((t, VIEWS.index(name)))
            if images:
                vectors.append(embedder.embed(images).astype(np.float16))
                times.extend(t for t, _ in meta)
                views.extend(v for _, v in meta)
            pending.clear()

        for t, frame in sample_frames(path, fps=fps, height=FRAME_HEIGHT):
            frames += 1
            if last is not None and np.abs(frame - last).mean() < HELD_FRAME_DIFF:
                continue  # same drawing as before: nothing new to search for
            last = frame
            kept += 1
            pending.append((t, frame))
            if len(pending) >= BATCH_FRAMES:
                flush()
                on_progress(t)
        flush()

        shard = self._shard(video_id)
        shard.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            shard,
            vectors=np.concatenate(vectors) if vectors else np.zeros((0, embedder.dim), np.float16),
            times=np.asarray(times, dtype=np.float32),
            views=np.asarray(views, dtype=np.uint8),
        )
        stat = Path(path).stat()
        self.videos[key] = {
            "id": video_id,
            "size": stat.st_size,
            "mtime": stat.st_mtime,
            "frames": frames,
            "kept": kept,
            "vectors": len(times),
        }
        self._save_registry()
        self._loaded = None
        return IndexStats(frames, kept, len(times), time.perf_counter() - start)

    def _save_registry(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self._registry_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.videos, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self._registry_path)  # never leave a half-written registry

    def _load(self):
        if self._loaded is None:
            parts = {"vectors": [], "times": [], "views": [], "video": []}
            paths = []
            for number, (path, entry) in enumerate(self.videos.items()):
                with np.load(self._shard(entry["id"])) as shard:
                    parts["vectors"].append(shard["vectors"])
                    parts["times"].append(shard["times"])
                    parts["views"].append(shard["views"])
                    parts["video"].append(np.full(len(shard["times"]), number, dtype=np.int32))
                paths.append(path)
            if paths:
                self._loaded = (*(np.concatenate(parts[k]) for k in parts), paths)
            else:
                empty = np.zeros(0)
                self._loaded = (np.zeros((0, 1), np.float16), empty, empty, empty, [])
        return self._loaded

    def vector_count(self) -> int:
        return len(self._load()[1])

    def search(self, queries: np.ndarray, top_k: int = 50) -> list[list[LocalHit]]:
        """For every query vector, the `top_k` most similar stored vectors, best first."""
        vectors, times, views, video_of, paths = self._load()
        if not len(times):
            return [[] for _ in range(len(queries))]
        queries = np.asarray(queries, dtype=np.float32)
        sims = np.empty((len(times), len(queries)), dtype=np.float32)
        for start in range(0, len(times), 65536):  # fp16 -> fp32 in chunks: bounded memory
            chunk = vectors[start : start + 65536].astype(np.float32)
            sims[start : start + len(chunk)] = chunk @ queries.T
        k = min(top_k, len(times))
        results = []
        for column in sims.T:
            best = np.argpartition(-column, k - 1)[:k]
            best = best[np.argsort(-column[best])]
            results.append(
                [
                    LocalHit(paths[video_of[i]], float(times[i]), VIEWS[views[i]], float(column[i]))
                    for i in best
                ]
            )
        return results
