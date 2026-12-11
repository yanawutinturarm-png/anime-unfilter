"""trace.moe client: anime frame -> AniList id, episode, timestamp, similarity.

API docs: https://soruly.github.io/trace.moe-api/ . Free tier (no key): 100 searches per
rolling 24 h, one request at a time; failed requests cost nothing. trace.moe compares an
MPEG-7 ColorLayout (an 8x8 grid of average colors over the whole frame), so heavy color
filters and crops both lower the similarity.
"""

import os
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from unfilter.search._http import (
    JsonCache,
    SearchError,
    cache_key,
    client_or_new,
    retry_request,
)

API = "https://api.trace.moe"
# anilistInfo adds titles; cutBorders=1 removes black bars from phone screenshots.
PARAMS = {"anilistInfo": "1", "cutBorders": "1"}
FOUND_SIMILARITY = 0.90  # the docs: below 90% is most likely a wrong match


@dataclass(frozen=True)
class TraceMoeHit:
    anilist_id: int
    title: str
    is_adult: bool
    episode: str | None  # "3", "7-8", "OVA", or None when unknown
    start: float  # seconds; the matching scene runs start..end
    at: float  # seconds; the best-matching frame
    end: float
    duration: float | None  # length of the whole video file
    similarity: float  # 0..1
    filename: str
    image_url: str  # preview links expire after 5 minutes: never use them as credit
    video_url: str

    @property
    def found(self) -> bool:
        return self.similarity >= FOUND_SIMILARITY

    @property
    def anilist_url(self) -> str:
        return f"https://anilist.co/anime/{self.anilist_id}"

    def credit(self) -> str:
        where = f"episode {self.episode} at" if self.episode else "at"
        return (
            f"{self.title} - {where} {format_time(self.at)} ({self.anilist_url}), "
            f"found via trace.moe, similarity {self.similarity:.1%}"
        )


@dataclass(frozen=True)
class TraceMoeResult:
    hits: list[TraceMoeHit]  # most similar first
    frame_count: int | None
    quota: int | None  # searches allowed per rolling 24 h
    quota_used: int | None
    cached: bool = False


@dataclass(frozen=True)
class Quota:
    id: str  # your IP address (guest) or account email
    priority: int
    concurrency: int
    quota: int
    quota_used: int

    @property
    def remaining(self) -> int:
        return max(self.quota - self.quota_used, 0)


def format_time(seconds: float) -> str:
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def format_episode(item: dict) -> str | None:
    """Episode label. Prefer episode_start/end (curated, AniList order) over `episode`,
    which is parsed from the filename and may be a number, a string, a list or null."""
    start, end = item.get("episode_start"), item.get("episode_end")
    if start is not None and end is not None:
        return str(start) if start == end else f"{start}-{end}"
    episode = item.get("episode")
    if isinstance(episode, list):
        numbers = [e for e in episode if isinstance(e, int | float)]
        if not numbers:
            return None
        low, high = min(numbers), max(numbers)
        return f"{low:g}" if low == high else f"{low:g}-{high:g}"
    if isinstance(episode, int | float):
        return f"{episode:g}"
    return str(episode) if episode else None


def _title(anilist: dict | int) -> str:
    if isinstance(anilist, int):
        return f"AniList {anilist}"  # anilistInfo lookup failed: only the id came back
    titles = anilist.get("title") or {}
    for candidate in (titles.get("english"), titles.get("romaji"), titles.get("native")):
        if candidate:
            return candidate
    synonyms = anilist.get("synonyms") or []
    return synonyms[0] if synonyms else f"AniList {anilist.get('id')}"


def parse_hit(item: dict) -> TraceMoeHit:
    anilist = item["anilist"]
    start, end = float(item["from"]), float(item["to"])
    return TraceMoeHit(
        anilist_id=anilist if isinstance(anilist, int) else int(anilist["id"]),
        title=_title(anilist),
        is_adult=bool(anilist.get("isAdult")) if isinstance(anilist, dict) else False,
        episode=format_episode(item),
        start=start,
        at=float(item.get("at", (start + end) / 2)),
        end=end,
        duration=item.get("duration"),
        similarity=float(item["similarity"]),
        filename=item.get("filename", ""),
        image_url=item.get("image", ""),
        video_url=item.get("video", ""),
    )


def parse_search(data: dict, cached: bool = False) -> TraceMoeResult:
    return TraceMoeResult(
        hits=[parse_hit(item) for item in data.get("result", [])],
        frame_count=data.get("frameCount"),
        quota=data.get("quota"),
        quota_used=data.get("quotaUsed"),
        cached=cached,
    )


def _body(response: httpx.Response) -> dict:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _quota_reason(response: httpx.Response) -> str | None:
    # HTTP 402 means either "quota depleted" (stop) or "concurrency limit" (retry).
    error = _body(response).get("error", "")
    if response.status_code == 402 and "quota" in error.lower():
        return f"{error}. It refills on a rolling 24 h window; check `unfilter quota`."
    return None


def _headers(api_key: str | None) -> dict[str, str]:
    key = api_key if api_key is not None else os.environ.get("TRACEMOE_API_KEY")
    return {"x-trace-key": key} if key else {}


def search(
    image: bytes,
    *,
    client: httpx.Client | None = None,
    cache: JsonCache | None = None,
    api_key: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
    content_type: str = "image/jpeg",
) -> TraceMoeResult:
    """Search one encoded image. Raises SearchError / QuotaExceeded on failure."""
    cache = cache if cache is not None else JsonCache()
    key = cache_key("tracemoe", PARAMS, image)
    if (stored := cache.get(key)) is not None:
        return parse_search(stored, cached=True)

    with client_or_new(client) as http:
        response = retry_request(
            lambda: http.post(
                f"{API}/search",
                params=PARAMS,
                files={"image": ("query.jpg", image, content_type)},
                headers=_headers(api_key),
            ),
            service="trace.moe",
            quota_exhausted=_quota_reason,
            sleep=sleep,
        )
    data = _body(response)
    if response.status_code != 200 or data.get("error"):
        detail = data.get("error") or response.text[:200]
        raise SearchError(f"trace.moe HTTP {response.status_code}: {detail}")
    cache.put(key, data)
    return parse_search(data)


def quota(
    *,
    client: httpx.Client | None = None,
    api_key: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Quota:
    """Your search quota (`GET /me`). Costs no quota itself."""
    with client_or_new(client) as http:
        response = retry_request(
            lambda: http.get(f"{API}/me", headers=_headers(api_key)),
            service="trace.moe",
            sleep=sleep,
        )
    data = _body(response)
    if response.status_code != 200:
        raise SearchError(f"trace.moe /me HTTP {response.status_code}: {data or response.text}")
    return Quota(
        id=str(data.get("id", "")),
        priority=int(data.get("priority", 0)),
        concurrency=int(data.get("concurrency", 1)),
        quota=int(data["quota"]),
        quota_used=int(data["quotaUsed"]),
    )
