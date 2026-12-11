"""Stage 1: reverse search. Find the original and its credit before restoring anything.

Offline by default: nothing leaves this PC. `search_image` looks the image up in the local
frame index (your own anime files, see local_index.py). With `online=True` it also sends every
variant to trace.moe (anime frames) and the full image to SauceNAO (fan art). Manual-search
links are always built (plain text, no request).
"""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from unfilter.io import load_image, save_png, to_uint8
from unfilter.search import embed, saucenao, tracemoe
from unfilter.search._http import JsonCache, QuotaExceeded, SearchError, client_or_new
from unfilter.search.frames import FrameError, grab_frame
from unfilter.search.links import ManualLink, manual_links
from unfilter.search.local_index import (
    DEFAULT_INDEX_DIR,
    Embeds,
    LocalHit,
    LocalIndex,
    with_margins,
)
from unfilter.search.variants import CropScore, draw_crop_scores, encode_jpeg, make_variants

TRACEMOE_MAX_SIDE = 640  # trace.moe's recommended size; bigger does not help
SAUCENAO_MAX_SIDE = 1024  # fan art keeps more detail
SAME_SCENE_SECONDS = 2.0  # hits this close in the same episode are one scene
LOCAL_TOP_K = 50  # raw vector hits per variant before merging into scenes
MAX_LOCAL_SCENES = 10
LOCAL_PREVIEWS = 3  # side-by-side images saved for the best local scenes


@dataclass
class SceneMatch:
    hit: tracemoe.TraceMoeHit
    variant: str  # the variant that matched best
    also_found_by: list[str] = field(default_factory=list)


@dataclass
class LocalScene:
    hit: LocalHit
    variant: str  # the variant that matched best
    also_found_by: list[str] = field(default_factory=list)


@dataclass
class SearchReport:
    image: str
    sha256: str
    width: int
    height: int
    created: str
    online: bool  # False: trace.moe / SauceNAO were not contacted at all
    variants: list[dict]  # {"name", "box"}
    crop_scores: list[CropScore]
    scenes: list[SceneMatch]  # trace.moe, most similar first
    best_by_variant: dict[str, float]  # best trace.moe similarity per variant
    tracemoe_errors: dict[str, str]  # variant -> error
    tracemoe_quota: tuple[int, int] | None  # (quota, used) per rolling 24 h
    sauce: saucenao.SauceNaoResult | None
    sauce_error: str | None
    links: list[ManualLink]
    run_dir: str | None = None
    local_scenes: list[LocalScene] = field(default_factory=list)  # most similar first
    local_best_by_variant: dict[str, float] = field(default_factory=dict)
    local_note: str | None = None  # why the local index was not searched, if it wasn't
    local_previews: list[str | None] = field(default_factory=list)  # per scene, top 3 only

    def ranked_matches(self) -> list[tuple[float, str, object]]:
        """(similarity 0..1, service, hit) for every match, best first."""
        rows = [(s.hit.similarity, "local", s.hit) for s in self.local_scenes]
        rows += [(s.hit.similarity, "trace.moe", s.hit) for s in self.scenes]
        if self.sauce:
            rows += [(h.similarity / 100, "SauceNAO", h) for h in self.sauce.hits]
        return sorted(rows, key=lambda row: row[0], reverse=True)

    @property
    def credits(self) -> list[str]:
        """Credit lines of every match above its service's threshold, best first."""
        return [hit.credit() for _, _, hit in self.ranked_matches() if hit.found]

    @property
    def found(self) -> bool:
        return bool(self.credits)

    @property
    def any_service_answered(self) -> bool:
        tracemoe_ok = len(self.best_by_variant) > 0
        sauce_ok = self.sauce is not None and self.sauce.skipped is None
        return tracemoe_ok or sauce_ok

    def to_dict(self) -> dict:
        sauce = None
        if self.sauce is not None or self.sauce_error:
            result = self.sauce or saucenao.SauceNaoResult(hits=[])
            sauce = {
                "skipped": result.skipped,
                "error": self.sauce_error,
                "note": result.note,
                "short_remaining": result.short_remaining,
                "long_remaining": result.long_remaining,
                "hits": [asdict(h) | {"found": h.found, "credit": h.credit()} for h in result.hits],
            }
        quota, used = self.tracemoe_quota or (None, None)
        return {
            "image": self.image,
            "sha256": self.sha256,
            "size": [self.width, self.height],
            "created": self.created,
            "online": self.online,
            "run_dir": self.run_dir,
            "found": self.found,
            "credits": self.credits,
            "variants": self.variants,
            "crop_scores": [asdict(s) | {"score": s.score} for s in self.crop_scores],
            "local": {
                "note": self.local_note,
                "best_similarity_by_variant": self.local_best_by_variant,
                "scenes": [
                    asdict(s.hit)
                    | {
                        "variant": s.variant,
                        "also_found_by": s.also_found_by,
                        "tier": s.hit.tier,
                        "found": s.hit.found,
                        "credit": s.hit.credit(),
                    }
                    for s in self.local_scenes
                ],
            },
            "tracemoe": {
                "quota": quota,
                "quota_used": used,
                "best_similarity_by_variant": self.best_by_variant,
                "errors": self.tracemoe_errors,
                "scenes": [
                    asdict(s.hit)
                    | {
                        "variant": s.variant,
                        "also_found_by": s.also_found_by,
                        "found": s.hit.found,
                        "credit": s.hit.credit(),
                    }
                    for s in self.scenes
                ],
            },
            "saucenao": sauce,
            "manual_links": [asdict(link) for link in self.links],
        }


def merge_scenes(raw: list[tuple[str, tracemoe.TraceMoeHit]]) -> list[SceneMatch]:
    """Collapse hits of the same scene found by several variants; best similarity wins."""
    scenes: list[SceneMatch] = []
    for variant, hit in sorted(raw, key=lambda item: item[1].similarity, reverse=True):
        for scene in scenes:
            same_scene = (
                scene.hit.anilist_id == hit.anilist_id
                and scene.hit.episode == hit.episode
                and abs(scene.hit.at - hit.at) <= SAME_SCENE_SECONDS
            )
            if same_scene:
                if variant != scene.variant and variant not in scene.also_found_by:
                    scene.also_found_by.append(variant)
                break
        else:
            scenes.append(SceneMatch(hit, variant))
    return scenes


def merge_local_scenes(raw: list[tuple[str, LocalHit]]) -> list[LocalScene]:
    """Same as merge_scenes for local hits: same file, within SAME_SCENE_SECONDS."""
    scenes: list[LocalScene] = []
    for variant, hit in sorted(raw, key=lambda item: item[1].similarity, reverse=True):
        for scene in scenes:
            if (
                scene.hit.video == hit.video
                and abs(scene.hit.time - hit.time) <= SAME_SCENE_SECONDS
            ):
                if variant != scene.variant and variant not in scene.also_found_by:
                    scene.also_found_by.append(variant)
                break
        else:
            scenes.append(LocalScene(hit, variant))
    return scenes


def _search_local(variants, index_dir, embedder, on_progress):
    """(scenes, best similarity per variant, note) from the local frame index."""
    index = LocalIndex(index_dir)
    if not index.exists():
        note = (
            f"no local index yet in {index_dir}: build one with "
            "`uv run unfilter index <your anime folder>`"
        )
        return [], {}, note
    try:
        model = embedder or embed.Embedder()
    except embed.ModelMissing as exc:
        return [], {}, str(exc)
    usable = [v for v in variants if not v.skip]  # empty crops match anything dark
    on_progress(f"local index <- {', '.join(v.name for v in usable)}")
    hits = list(
        zip(
            usable,
            index.search(model.embed([v.image for v in usable]), top_k=LOCAL_TOP_K),
            strict=True,
        )
    )
    best = {v.name: (found[0].similarity if found else 0.0) for v, found in hits}
    raw = [(v.name, hit) for v, found in hits for hit in found]
    return rank_local_scenes(raw)[:MAX_LOCAL_SCENES], best, None


def rank_local_scenes(raw: list[tuple[str, LocalHit]]) -> list[LocalScene]:
    """Merge hits into scenes, then give every scene its margin over other places (the
    number that decides FOUND / probable / low)."""
    scenes = merge_local_scenes(raw)
    hits = with_margins([scene.hit for scene in scenes])
    return [
        LocalScene(hit, scene.variant, scene.also_found_by)
        for hit, scene in zip(hits, scenes, strict=True)
    ]


def side_by_side(left: np.ndarray, right: np.ndarray, gap: int = 8) -> np.ndarray:
    """`right` scaled to the height of `left`, placed next to it on white."""
    height = left.shape[0]
    width = max(1, round(right.shape[1] * height / right.shape[0]))
    right_im = Image.fromarray(to_uint8(right)).resize((width, height), Image.Resampling.LANCZOS)
    canvas = np.ones((height, left.shape[1] + gap + width, 3), dtype=np.float32)
    canvas[:, : left.shape[1]] = left
    canvas[:, left.shape[1] + gap :] = np.asarray(right_im, dtype=np.float32) / 255.0
    return canvas


def _save_local_previews(img, scenes, run_dir: Path, first_number: int) -> list[str | None]:
    """Query | matching frame for the best scenes. Returns one path (or None) per scene."""
    saved: list[str | None] = []
    for rank, scene in enumerate(scenes[:LOCAL_PREVIEWS], start=1):
        try:
            frame = grab_frame(scene.hit.video, scene.hit.time)
        except FrameError:
            saved.append(None)  # the file moved or was deleted since indexing: no preview
            continue
        path = run_dir / f"{first_number + rank - 1:02d}_local_match_{rank}.png"
        save_png(side_by_side(img, frame), path)
        saved.append(str(path))
    return saved


def search_image(
    path: str | Path,
    *,
    source_url: str | None = None,
    use_local: bool = True,
    index_dir: Path = DEFAULT_INDEX_DIR,
    embedder: Embeds | None = None,
    online: bool = False,
    use_saucenao: bool = True,
    use_cache: bool = True,
    run_dir: Path | None = None,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
    on_progress: Callable[[str], None] = lambda message: None,
) -> SearchReport:
    """Reverse-search one image. Service failures are recorded in the report, not raised.

    Unless `online` is True no HTTP client is even created, so nothing can leave the PC.
    """
    path = Path(path)
    links = manual_links(source_url)  # validate the URL before spending any quota
    img = load_image(path)
    variants, scores = make_variants(img)
    if run_dir is not None:
        save_png(img, run_dir / "00_input.png")
        for number, variant in enumerate(variants, start=1):
            save_png(variant.image, run_dir / f"{number:02d}_{variant.name}.png")
        save_png(
            draw_crop_scores(img, scores), run_dir / f"{len(variants) + 1:02d}_crop_scores.png"
        )

    local_scenes, local_best, local_note, previews = [], {}, None, []
    if use_local:
        local_scenes, local_best, local_note = _search_local(
            variants, index_dir, embedder, on_progress
        )
        if run_dir is not None:
            previews = _save_local_previews(img, local_scenes, run_dir, len(variants) + 2)

    raw, best_by_variant, errors, quota, sauce, sauce_error = [], {}, {}, None, None, None
    if online:
        raw, best_by_variant, errors, quota, sauce, sauce_error = _search_online(
            variants, use_saucenao, JsonCache(enabled=use_cache), client, sleep, on_progress
        )

    report = SearchReport(
        image=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        width=img.shape[1],
        height=img.shape[0],
        created=datetime.now().isoformat(timespec="seconds"),
        online=online,
        variants=[{"name": v.name, "box": list(v.box)} for v in variants],
        crop_scores=scores,
        scenes=merge_scenes(raw),
        best_by_variant=best_by_variant,
        tracemoe_errors=errors,
        tracemoe_quota=quota,
        sauce=sauce,
        sauce_error=sauce_error,
        links=links,
        run_dir=str(run_dir) if run_dir is not None else None,
        local_scenes=local_scenes,
        local_best_by_variant=local_best,
        local_note=local_note,
        local_previews=previews,
    )
    if run_dir is not None:
        (run_dir / "search.json").write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return report


def _search_online(variants, use_saucenao, cache, client, sleep, on_progress):
    """trace.moe for every variant (one at a time), then SauceNAO for the full image."""
    raw: list[tuple[str, tracemoe.TraceMoeHit]] = []
    best_by_variant: dict[str, float] = {}
    errors: dict[str, str] = {}
    quota = None
    sauce, sauce_error = None, None
    quota_gone = False
    with client_or_new(client) as http:
        # One request at a time: the free tier rejects parallel searches (HTTP 402).
        for variant in variants:
            if quota_gone or variant.skip:
                errors[variant.name] = f"skipped: {variant.skip or 'trace.moe quota used up'}"
                continue
            on_progress(f"trace.moe <- {variant.name}")
            image_bytes = encode_jpeg(variant.image, TRACEMOE_MAX_SIDE)
            try:
                result = tracemoe.search(image_bytes, client=http, cache=cache, sleep=sleep)
            except QuotaExceeded as exc:
                errors[variant.name] = str(exc)
                quota_gone = True
                continue
            except SearchError as exc:
                errors[variant.name] = str(exc)
                continue
            if result.quota is not None and not result.cached:
                quota = (result.quota, result.quota_used)
            best_by_variant[variant.name] = max((h.similarity for h in result.hits), default=0.0)
            raw += [(variant.name, hit) for hit in result.hits]

        if use_saucenao:
            on_progress("SauceNAO <- full")
            try:
                sauce = saucenao.search(
                    encode_jpeg(variants[0].image, SAUCENAO_MAX_SIDE),
                    client=http,
                    cache=cache,
                    sleep=sleep,
                )
            except SearchError as exc:
                sauce_error = str(exc)
    return raw, best_by_variant, errors, quota, sauce, sauce_error
