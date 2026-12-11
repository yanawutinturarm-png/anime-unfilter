"""Retry/backoff and JSON cache shared by the search clients. No network: fake responses."""

import httpx
import pytest

from unfilter.search._http import (
    MAX_RETRIES,
    JsonCache,
    QuotaExceeded,
    SearchError,
    backoff_delay,
    cache_key,
    retry_request,
)


def scripted(*responses):
    """A `send` callable that returns (or raises) the given items in order and counts calls."""
    items = list(responses)
    calls = []

    def send():
        calls.append(1)
        item = items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return send, calls


def test_backoff_doubles_from_one_second():
    assert [backoff_delay(attempt, None) for attempt in range(5)] == [1, 2, 4, 8, 16]


def test_backoff_honours_retry_after_but_caps_it():
    assert backoff_delay(0, "7") == 7
    assert backoff_delay(0, "9999") == 60
    assert backoff_delay(2, "not-a-number") == 4


def test_retries_429_then_succeeds():
    sleeps = []
    send, calls = scripted(httpx.Response(429), httpx.Response(429), httpx.Response(200))
    response = retry_request(send, service="demo", sleep=sleeps.append)
    assert response.status_code == 200
    assert len(calls) == 3
    assert sleeps == [1, 2]


def test_uses_retry_after_header():
    sleeps = []
    send, _ = scripted(httpx.Response(503, headers={"Retry-After": "7"}), httpx.Response(200))
    retry_request(send, service="demo", sleep=sleeps.append)
    assert sleeps == [7]


def test_gives_up_after_max_retries():
    sleeps = []
    send, calls = scripted(*[httpx.Response(504)] * (MAX_RETRIES + 1))
    with pytest.raises(SearchError, match="504"):
        retry_request(send, service="demo", sleep=sleeps.append)
    assert len(calls) == MAX_RETRIES + 1
    assert sleeps == [1, 2, 4, 8, 16]


def test_quota_hook_stops_without_retrying():
    sleeps = []
    send, calls = scripted(httpx.Response(402))
    with pytest.raises(QuotaExceeded, match="quota used up"):
        retry_request(
            send, service="demo", sleep=sleeps.append, quota_exhausted=lambda r: "quota used up"
        )
    assert len(calls) == 1
    assert sleeps == []


def test_non_retry_status_is_returned_untouched():
    sleeps = []
    send, calls = scripted(httpx.Response(400, json={"error": "bad image"}))
    response = retry_request(send, service="demo", sleep=sleeps.append)
    assert response.status_code == 400
    assert len(calls) == 1
    assert sleeps == []


def test_network_errors_are_retried():
    sleeps = []
    send, calls = scripted(httpx.ConnectError("offline"), httpx.Response(200))
    assert retry_request(send, service="demo", sleep=sleeps.append).status_code == 200
    assert len(calls) == 2


def test_network_error_message_after_retries():
    send, _ = scripted(*[httpx.ConnectError("offline")] * (MAX_RETRIES + 1))
    with pytest.raises(SearchError, match="network error"):
        retry_request(send, service="demo", sleep=lambda s: None)


def test_cache_key_depends_on_service_params_and_bytes():
    base = cache_key("tracemoe", {"a": 1}, b"img")
    assert base == cache_key("tracemoe", {"a": 1}, b"img")
    assert base != cache_key("saucenao", {"a": 1}, b"img")
    assert base != cache_key("tracemoe", {"a": 2}, b"img")
    assert base != cache_key("tracemoe", {"a": 1}, b"other")
    assert base.startswith("tracemoe/")


def test_cache_round_trip(tmp_path):
    cache = JsonCache(tmp_path)
    key = cache_key("tracemoe", {}, b"img")
    assert cache.get(key) is None
    cache.put(key, {"result": [1, 2]})
    assert cache.get(key) == {"result": [1, 2]}
    assert (tmp_path / f"{key}.json").is_file()


def test_disabled_cache_never_stores(tmp_path):
    cache = JsonCache(tmp_path, enabled=False)
    key = cache_key("tracemoe", {}, b"img")
    cache.put(key, {"x": 1})
    assert cache.get(key) is None
    assert not any(tmp_path.iterdir())


def test_cache_dir_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("UNFILTER_CACHE_DIR", str(tmp_path))
    assert JsonCache().root == tmp_path
