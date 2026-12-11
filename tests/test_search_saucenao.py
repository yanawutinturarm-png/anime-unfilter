"""SauceNAO client against fake responses (tests/fixtures/search). No real network."""

import httpx
import pytest

from unfilter.search import saucenao
from unfilter.search._http import JsonCache, QuotaExceeded, SearchError


def mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def no_sleep(seconds):
    pass


@pytest.fixture
def search_json(fixture_json):
    return fixture_json("search/saucenao_search.json")


def test_no_key_skips_without_any_request(monkeypatch):
    monkeypatch.delenv("SAUCENAO_API_KEY", raising=False)

    def handler(request):
        raise AssertionError("must not call SauceNAO without a key")

    result = saucenao.search(b"img", client=mock_client(handler), cache=JsonCache(enabled=False))
    assert result.hits == []
    assert "SAUCENAO_API_KEY" in result.skipped


def test_parse_authors_titles_and_links(search_json):
    hits = saucenao.parse_search(search_json).hits
    pixiv, booru, twitter, multi = hits

    assert pixiv.title == "Neon Night"
    assert (pixiv.author, pixiv.index) == ("ExampleArtist", "Pixiv Images")
    assert pixiv.urls[0].startswith("https://www.pixiv.net/")
    assert pixiv.similarity == pytest.approx(93.21)
    assert pixiv.found

    # The artist's original post (`source`) comes before the booru mirrors.
    assert booru.urls[0] == "https://twitter.com/booru_artist/status/555"
    assert len(booru.urls) == 3
    assert (booru.title, booru.author, booru.index) == ("example anime", "booru_artist", "Danbooru")

    assert twitter.author == "@tweet_artist"
    assert twitter.title is None
    assert not twitter.found  # 61.5 < 80

    assert multi.author == "artist_a, artist_b"
    assert multi.title is None


def test_credit_line(search_json):
    pixiv = saucenao.parse_search(search_json).hits[0]
    assert pixiv.credit() == (
        "Neon Night by ExampleArtist - "
        "https://www.pixiv.net/member_illust.php?mode=medium&illust_id=11111111 "
        "(Pixiv Images), found via SauceNAO, similarity 93.2%"
    )


def test_remaining_searches(search_json):
    result = saucenao.parse_search(search_json)
    assert (result.short_remaining, result.long_remaining) == (3, 97)


def test_search_request_shape(search_json):
    seen = []

    def handler(request):
        request.read()
        seen.append(request)
        return httpx.Response(200, json=search_json)

    result = saucenao.search(
        b"\xff\xd8fake-jpeg",
        client=mock_client(handler),
        cache=JsonCache(enabled=False),
        api_key="test-key",
    )
    (request,) = seen
    assert request.method == "POST"
    assert request.url.host == "saucenao.com"
    params = request.url.params
    assert (params["output_type"], params["db"], params["hide"]) == ("2", "999", "2")
    assert params["api_key"] == "test-key"
    assert b'name="file"' in request.content
    assert len(result.hits) == 4


def test_key_read_from_env(search_json, monkeypatch):
    monkeypatch.setenv("SAUCENAO_API_KEY", "env-key")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=search_json)

    saucenao.search(b"img", client=mock_client(handler), cache=JsonCache(enabled=False))
    assert seen[0].url.params["api_key"] == "env-key"


def test_cache_ignores_the_api_key(search_json, tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=search_json)

    client, cache = mock_client(handler), JsonCache(tmp_path)
    saucenao.search(b"same", client=client, cache=cache, api_key="key-1")
    again = saucenao.search(b"same", client=client, cache=cache, api_key="key-2")
    assert len(calls) == 1
    assert again.cached
    assert not any("key-1" in p.read_text() for p in tmp_path.rglob("*.json"))


def test_daily_limit_is_not_retried(fixture_json):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, json=fixture_json("search/saucenao_daily_limit.json"))

    with pytest.raises(QuotaExceeded, match="Daily Search Limit"):
        saucenao.search(
            b"img",
            client=mock_client(handler),
            cache=JsonCache(enabled=False),
            api_key="k",
            sleep=no_sleep,
        )
    assert len(calls) == 1


def test_short_rate_limit_is_retried(fixture_json, search_json):
    replies = [
        httpx.Response(429, json=fixture_json("search/saucenao_rate_limit.json")),
        httpx.Response(200, json=search_json),
    ]
    sleeps = []
    result = saucenao.search(
        b"img",
        client=mock_client(lambda request: replies.pop(0)),
        cache=JsonCache(enabled=False),
        api_key="k",
        sleep=sleeps.append,
    )
    assert sleeps == [1]
    assert result.hits


def test_negative_status_raises_with_message(fixture_json):
    def handler(request):
        return httpx.Response(200, json=fixture_json("search/saucenao_bad_image.json"))

    with pytest.raises(SearchError, match="not a valid image"):
        saucenao.search(
            b"img", client=mock_client(handler), cache=JsonCache(enabled=False), api_key="k"
        )


def test_invalid_key(monkeypatch):
    def handler(request):
        return httpx.Response(403, text="Forbidden")

    with pytest.raises(SearchError, match="SAUCENAO_API_KEY"):
        saucenao.search(
            b"img", client=mock_client(handler), cache=JsonCache(enabled=False), api_key="bad"
        )


def test_clean_index_name():
    assert saucenao.clean_index_name("Index #5: Pixiv Images - 1_p0.jpg") == "Pixiv Images"
    assert saucenao.clean_index_name("Index #41: Twitter - 16_p0.jpg") == "Twitter"
    assert saucenao.clean_index_name("weird") == "weird"
