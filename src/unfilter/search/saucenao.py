"""SauceNAO client (key from SAUCENAO_API_KEY): source URLs, author, similarity.

Best for fan art (pixiv, Twitter/X, boorus). Needs a free account's API key; the free tier
allows a few searches per 30 s and a daily cap, both reported in every response header.
"""

import os
import re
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

API = "https://saucenao.com/search.php"
# output_type=2 -> JSON, db=999 -> every index, hide=2 -> hide expected + suspected explicit.
PARAMS = {"output_type": "2", "numres": "8", "db": "999", "hide": "2"}
FOUND_SIMILARITY = 80.0  # percent; below this SauceNAO matches are usually look-alikes
NO_KEY = "no SAUCENAO_API_KEY set; put it in .env (see README) to search SauceNAO"
# Each index names its artist differently; first non-empty field wins.
AUTHOR_FIELDS = ("member_name", "author_name", "creator", "artist", "author", "user_name")


@dataclass(frozen=True)
class SauceHit:
    similarity: float  # percent, 0..100
    title: str | None
    author: str | None
    urls: list[str]  # the artist's original post first when SauceNAO knows it
    index: str  # e.g. "Pixiv Images", "Danbooru", "Twitter"

    @property
    def found(self) -> bool:
        return self.similarity >= FOUND_SIMILARITY

    def credit(self) -> str:
        link = self.urls[0] if self.urls else "no link"
        return (
            f"{self.title or 'Untitled'} by {self.author or 'unknown artist'} - {link} "
            f"({self.index}), found via SauceNAO, similarity {self.similarity:.1f}%"
        )


@dataclass(frozen=True)
class SauceNaoResult:
    hits: list[SauceHit]  # most similar first
    short_remaining: int | None = None  # searches left in the current 30 s window
    long_remaining: int | None = None  # searches left today
    note: str | None = None  # partial failure reported by SauceNAO
    skipped: str | None = None  # why no search was sent (e.g. no API key)
    cached: bool = False


def clean_index_name(name: str) -> str:
    """'Index #5: Pixiv Images - 123_p0.jpg' -> 'Pixiv Images'."""
    match = re.match(r"Index #\d+: (.*?)(?: - .*)?$", name)
    return match.group(1) if match else name


def _strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()


def _is_url(value) -> bool:
    return isinstance(value, str) and value.startswith(("http://", "https://"))


def _author(data: dict) -> str | None:
    for field in AUTHOR_FIELDS:
        value = data.get(field)
        if isinstance(value, list):
            value = ", ".join(str(v) for v in value if v)
        if value:
            return str(value)
    handle = data.get("twitter_user_handle")
    return f"@{handle}" if handle else None


def _title(data: dict) -> str | None:
    for value in (data.get("title"), data.get("material"), data.get("eng_name")):
        if value:
            return str(value)
    source = data.get("source")  # on the anime index `source` is the show's name
    return source if source and not _is_url(source) else None


def parse_hit(item: dict) -> SauceHit:
    header, data = item.get("header", {}), item.get("data", {})
    urls = list(data.get("ext_urls") or [])
    if _is_url(data.get("source")) and data["source"] not in urls:
        urls.insert(0, data["source"])
    return SauceHit(
        similarity=float(header.get("similarity", 0)),
        title=_title(data),
        author=_author(data),
        urls=urls,
        index=clean_index_name(header.get("index_name", "")),
    )


def _int_or_none(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_search(data: dict, cached: bool = False) -> SauceNaoResult:
    header = data.get("header", {})
    status = _int_or_none(header.get("status")) or 0
    message = _strip_html(str(header.get("message", "")))
    if status < 0:  # negative = problem with our request (bad image, bad key, ...)
        raise SearchError(f"SauceNAO: {message or f'status {status}'}")
    hits = [parse_hit(item) for item in data.get("results") or []]
    hits.sort(key=lambda hit: hit.similarity, reverse=True)
    return SauceNaoResult(
        hits=hits,
        short_remaining=_int_or_none(header.get("short_remaining")),
        long_remaining=_int_or_none(header.get("long_remaining")),
        # positive = some index servers failed; results may be incomplete
        note=(message or f"status {status}: some indexes did not answer") if status > 0 else None,
        cached=cached,
    )


def _body(response: httpx.Response) -> dict:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _quota_reason(response: httpx.Response) -> str | None:
    # 429 is either the 30-second window (retry) or the daily cap (stop).
    header = _body(response).get("header", {})
    message = _strip_html(str(header.get("message", "")))
    if response.status_code == 429 and (
        "daily" in message.lower() or _int_or_none(header.get("long_remaining")) == 0
    ):
        return message or "daily search limit reached"
    return None


def search(
    image: bytes,
    *,
    client: httpx.Client | None = None,
    cache: JsonCache | None = None,
    api_key: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
    content_type: str = "image/jpeg",
) -> SauceNaoResult:
    """Search one encoded image. Without an API key nothing is sent (result.skipped)."""
    key = api_key or os.environ.get("SAUCENAO_API_KEY")
    if not key:
        return SauceNaoResult(hits=[], skipped=NO_KEY)
    cache = cache if cache is not None else JsonCache()
    entry = cache_key("saucenao", PARAMS, image)  # the API key is deliberately not part of it
    if (stored := cache.get(entry)) is not None:
        return parse_search(stored, cached=True)

    with client_or_new(client) as http:
        response = retry_request(
            lambda: http.post(
                API,
                params={**PARAMS, "api_key": key},
                files={"file": ("query.jpg", image, content_type)},
            ),
            service="SauceNAO",
            quota_exhausted=_quota_reason,
            sleep=sleep,
        )
    if response.status_code == 403:
        raise SearchError("SauceNAO rejected the key (HTTP 403): check SAUCENAO_API_KEY")
    data = _body(response)
    if response.status_code != 200:
        detail = _strip_html(str(data.get("header", {}).get("message", ""))) or response.text
        raise SearchError(f"SauceNAO HTTP {response.status_code}: {detail[:200]}")
    result = parse_search(data)  # raises on negative status, so errors are never cached
    cache.put(entry, data)
    return result
