"""HTTP helpers shared by the search clients: retry with exponential backoff + a JSON cache."""

import hashlib
import json
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

from unfilter import __version__

USER_AGENT = f"unfilter/{__version__} (personal research tool)"
# 402 = trace.moe concurrency limit, 429 = rate limit, 503/504 = server busy.
RETRY_STATUSES = frozenset({402, 429, 503, 504})
MAX_RETRIES = 5
BASE_DELAY = 1.0  # seconds; doubles every retry: 1, 2, 4, 8, 16 (31 s in total)
MAX_DELAY = 60.0


class SearchError(RuntimeError):
    """A search service failed in a way that retrying will not fix."""


class QuotaExceeded(SearchError):
    """The daily search quota is used up; stop sending requests to that service."""


def make_client() -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(60.0, connect=15.0),
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    )


@contextmanager
def client_or_new(client: httpx.Client | None) -> Iterator[httpx.Client]:
    """Use the caller's client, or open (and afterwards close) a fresh one."""
    if client is not None:
        yield client
        return
    with make_client() as new_client:
        yield new_client


def backoff_delay(attempt: int, retry_after: str | None) -> float:
    """Seconds to wait before retry number `attempt` (0-based)."""
    if retry_after is not None:
        try:
            return min(float(retry_after), MAX_DELAY)
        except ValueError:
            pass  # HTTP-date form or junk: fall back to exponential backoff
    return min(BASE_DELAY * 2**attempt, MAX_DELAY)


def retry_request(
    send: Callable[[], httpx.Response],
    *,
    service: str,
    quota_exhausted: Callable[[httpx.Response], str | None] = lambda response: None,
    sleep: Callable[[float], None] = time.sleep,
    max_retries: int = MAX_RETRIES,
) -> httpx.Response:
    """Call `send()` until it returns a non-retryable response.

    Retries network errors and RETRY_STATUSES with exponential backoff. `quota_exhausted`
    returns a reason when a retryable status actually means "quota gone" (retrying can't
    help), which raises QuotaExceeded immediately. Other statuses (200, 400, 403, ...) are
    returned for the caller to interpret.
    """
    for attempt in range(max_retries + 1):
        last_try = attempt == max_retries
        try:
            response = send()
        except httpx.TransportError as exc:  # timeout, DNS failure, connection reset
            if last_try:
                raise SearchError(f"{service}: network error: {exc}") from exc
            sleep(backoff_delay(attempt, None))
            continue
        if response.status_code not in RETRY_STATUSES:
            return response
        reason = quota_exhausted(response)
        if reason:
            raise QuotaExceeded(f"{service}: {reason}")
        if last_try:
            raise SearchError(f"{service}: HTTP {response.status_code} after {max_retries} retries")
        sleep(backoff_delay(attempt, response.headers.get("retry-after")))
    raise AssertionError("unreachable")


def cache_key(service: str, params: dict, payload: bytes) -> str:
    """'<service>/<sha256>' of the request parameters and the exact bytes sent."""
    digest = hashlib.sha256()
    digest.update(json.dumps(params, sort_keys=True).encode())
    digest.update(hashlib.sha256(payload).digest())
    return f"{service}/{digest.hexdigest()}"


class JsonCache:
    """Successful API responses on disk, so repeating a search costs no quota."""

    def __init__(self, root: Path | None = None, enabled: bool = True):
        default = Path.home() / ".cache" / "unfilter"
        self.root = Path(root or os.environ.get("UNFILTER_CACHE_DIR") or default)
        self.enabled = enabled

    def _path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def get(self, key: str) -> dict | None:
        if not self.enabled:
            return None
        try:
            return json.loads(self._path(key).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # missing or corrupt entry: treat as a miss

    def put(self, key: str, data: dict) -> None:
        if not self.enabled:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
