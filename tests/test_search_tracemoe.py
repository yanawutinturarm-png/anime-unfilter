"""trace.moe client against fake responses (tests/fixtures/search). No real network."""

import httpx
import pytest

from unfilter.search import tracemoe
from unfilter.search._http import JsonCache, QuotaExceeded, SearchError


def mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def no_sleep(seconds):
    pass


@pytest.fixture
def search_json(fixture_json):
    return fixture_json("search/tracemoe_search.json")


def test_parse_full_hit(search_json):
    result = tracemoe.parse_search(search_json)
    hit = result.hits[0]
    assert hit.anilist_id == 101
    assert hit.title == "Example Anime"
    assert hit.episode == "3"
    assert (hit.start, hit.at, hit.end) == (754.25, 755.3333, 756.5)
    assert hit.similarity == pytest.approx(0.9621)
    assert hit.found
    assert hit.anilist_url == "https://anilist.co/anime/101"
    assert (result.quota, result.quota_used, result.frame_count) == (100, 12, 745506)


def test_title_falls_back_to_romaji_and_episode_range(search_json):
    hit = tracemoe.parse_search(search_json).hits[1]
    assert hit.title == "Daini no Rei"
    assert hit.episode == "7-8"
    assert not hit.found  # 0.88 < 0.90


def test_bare_anilist_id_and_missing_fields(search_json):
    hit = tracemoe.parse_search(search_json).hits[2]
    assert hit.title == "AniList 303"
    assert hit.episode is None
    assert hit.at == 12.0  # no "at" field: middle of from/to


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        ({"episode_start": 2, "episode_end": 2, "episode": 99}, "2"),
        ({"episode_start": 1, "episode_end": 12}, "1-12"),
        ({"episode": 5}, "5"),
        ({"episode": 12.5}, "12.5"),
        ({"episode": "OVA"}, "OVA"),
        ({"episode": [3, 1, 2]}, "1-3"),
        ({"episode": []}, None),
        ({"episode": None}, None),
        ({}, None),
    ],
)
def test_format_episode(item, expected):
    assert tracemoe.format_episode(item) == expected


@pytest.mark.parametrize(
    ("seconds", "text"), [(0, "0:00"), (65.4, "1:05"), (755.33, "12:35"), (3725, "1:02:05")]
)
def test_format_time(seconds, text):
    assert tracemoe.format_time(seconds) == text


def test_credit_line(search_json):
    hit = tracemoe.parse_search(search_json).hits[0]
    assert hit.credit() == (
        "Example Anime - episode 3 at 12:35 (https://anilist.co/anime/101), "
        "found via trace.moe, similarity 96.2%"
    )


def test_search_sends_multipart_image(search_json, tmp_path, monkeypatch):
    monkeypatch.delenv("TRACEMOE_API_KEY", raising=False)
    seen = []

    def handler(request):
        request.read()
        seen.append(request)
        return httpx.Response(200, json=search_json)

    result = tracemoe.search(
        b"\xff\xd8fake-jpeg",
        client=mock_client(handler),
        cache=JsonCache(tmp_path),
        sleep=no_sleep,
    )
    (request,) = seen
    assert request.method == "POST"
    assert str(request.url).startswith("https://api.trace.moe/search")
    assert request.url.params["anilistInfo"] == "1"
    assert request.url.params["cutBorders"] == "1"
    assert b'name="image"' in request.content
    assert b"fake-jpeg" in request.content
    assert "x-trace-key" not in request.headers
    assert len(result.hits) == 3
    assert not result.cached


def test_api_key_goes_in_header(search_json, monkeypatch):
    monkeypatch.setenv("TRACEMOE_API_KEY", "sponsor-key")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=search_json)

    tracemoe.search(b"img", client=mock_client(handler), cache=JsonCache(enabled=False))
    assert seen[0].headers["x-trace-key"] == "sponsor-key"


def test_second_search_comes_from_cache(search_json, tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=search_json)

    client, cache = mock_client(handler), JsonCache(tmp_path)
    tracemoe.search(b"same-bytes", client=client, cache=cache)
    again = tracemoe.search(b"same-bytes", client=client, cache=cache)
    assert len(calls) == 1
    assert again.cached
    assert again.hits[0].title == "Example Anime"


def test_quota_depleted_is_not_retried(fixture_json):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(402, json=fixture_json("search/tracemoe_quota_depleted.json"))

    with pytest.raises(QuotaExceeded, match="quota"):
        tracemoe.search(
            b"img", client=mock_client(handler), cache=JsonCache(enabled=False), sleep=no_sleep
        )
    assert len(calls) == 1


def test_concurrency_limit_is_retried(fixture_json, search_json):
    replies = [
        httpx.Response(402, json=fixture_json("search/tracemoe_concurrency.json")),
        httpx.Response(200, json=search_json),
    ]
    sleeps = []
    result = tracemoe.search(
        b"img",
        client=mock_client(lambda request: replies.pop(0)),
        cache=JsonCache(enabled=False),
        sleep=sleeps.append,
    )
    assert sleeps == [1]
    assert result.hits


def test_error_field_raises():
    def handler(request):
        return httpx.Response(400, json={"error": "Failed to process image"})

    with pytest.raises(SearchError, match="Failed to process image"):
        tracemoe.search(b"img", client=mock_client(handler), cache=JsonCache(enabled=False))


def test_errors_are_not_cached(tmp_path):
    def handler(request):
        return httpx.Response(400, json={"error": "Failed to process image"})

    with pytest.raises(SearchError):
        tracemoe.search(b"img", client=mock_client(handler), cache=JsonCache(tmp_path))
    assert not any(tmp_path.rglob("*.json"))


def test_quota_helper(fixture_json):
    def handler(request):
        assert request.url.path == "/me"
        return httpx.Response(200, json=fixture_json("search/tracemoe_me.json"))

    quota = tracemoe.quota(client=mock_client(handler))
    assert (quota.quota, quota.quota_used, quota.remaining) == (100, 43, 57)
    assert quota.concurrency == 1
