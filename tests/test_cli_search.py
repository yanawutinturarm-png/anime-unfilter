"""`unfilter search` / `unfilter quota` end to end. Online calls are answered by fixtures."""

import json
from types import SimpleNamespace

import httpx
import pytest
from conftest import make_clean_image
from typer.testing import CliRunner

from unfilter.cli import app, load_env_file
from unfilter.io import save_png
from unfilter.search import _http

runner = CliRunner()


@pytest.fixture
def services(monkeypatch, tmp_path, fixture_json):
    """Fake trace.moe + SauceNAO. Edit `replies` to change answers; `calls` records requests."""
    replies = {
        "search": (200, fixture_json("search/tracemoe_search.json")),
        "me": (200, fixture_json("search/tracemoe_me.json")),
        "saucenao": (200, fixture_json("search/saucenao_search.json")),
    }
    calls = {"search": 0, "me": 0, "saucenao": 0}

    def handler(request):
        if request.url.host == "api.trace.moe" and request.url.path in ("/search", "/me"):
            name = request.url.path.strip("/")
        elif request.url.host == "saucenao.com":
            name = "saucenao"
        else:
            raise AssertionError(f"unexpected request to {request.url}")
        calls[name] += 1
        status, body = replies[name]
        return httpx.Response(status, json=body)

    monkeypatch.setattr(
        _http, "make_client", lambda: httpx.Client(transport=httpx.MockTransport(handler))
    )
    monkeypatch.chdir(tmp_path)  # runs/ lands here, and no real .env gets loaded
    monkeypatch.setenv("UNFILTER_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("SAUCENAO_API_KEY", "test-key")
    monkeypatch.delenv("TRACEMOE_API_KEY", raising=False)
    monkeypatch.setenv("COLUMNS", "200")  # wide table, no wrapping in assertions
    return SimpleNamespace(replies=replies, calls=calls)


@pytest.fixture
def image_file(tmp_path):
    path = tmp_path / "query.png"
    save_png(make_clean_image(), path)
    return path


def test_default_search_never_touches_the_network(services, image_file, monkeypatch):
    def no_network():
        raise AssertionError("offline mode must not create an HTTP client")

    monkeypatch.setattr(_http, "make_client", no_network)
    result = runner.invoke(app, ["search", str(image_file)])
    assert result.exit_code == 0, result.output
    assert "--online" in result.output  # tells the user how to opt in
    assert services.calls == {"search": 0, "me": 0, "saucenao": 0}
    assert "https://ascii2d.net/" in result.output  # manual links are plain text, still shown


def test_offline_report_says_so(services, image_file, tmp_path):
    runner.invoke(app, ["search", str(image_file), "--json", str(tmp_path / "out.json")])
    report = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert report["online"] is False
    assert report["tracemoe"]["scenes"] == []
    assert report["saucenao"] is None


def test_search_prints_credit_and_writes_report(services, image_file, tmp_path):
    out = str(tmp_path / "out.json")
    result = runner.invoke(app, ["search", "--online", str(image_file), "--json", out])
    assert result.exit_code == 0, result.output
    assert "FOUND" in result.output
    assert "Example Anime - episode 3 at 12:35" in result.output
    assert "Neon Night by ExampleArtist" in result.output
    assert "Credit the artist" in result.output
    assert services.calls == {"search": 4, "me": 0, "saucenao": 1}  # 4 variants, full only

    report = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert report["found"] is True
    assert [v["name"] for v in report["variants"]] == [
        "full",
        "least_filtered",
        "grayscale",
        "center",
    ]
    scenes = report["tracemoe"]["scenes"]
    assert len(scenes) == 3  # the same 3 hits came back for every variant: merged
    assert scenes[0]["also_found_by"] == ["least_filtered", "grayscale", "center"]
    assert report["tracemoe"]["quota_used"] == 12
    assert len(report["saucenao"]["hits"]) == 4
    assert report["credits"][0].startswith("Example Anime")

    (run_dir,) = (tmp_path / "runs").glob("*_search_query")
    saved = sorted(p.name for p in run_dir.iterdir())
    assert saved == [
        "00_input.png",
        "01_full.png",
        "02_least_filtered.png",
        "03_grayscale.png",
        "04_center.png",
        "05_crop_scores.png",
        "search.json",
    ]


def test_second_run_is_served_from_cache(services, image_file):
    runner.invoke(app, ["search", "--online", str(image_file)])
    result = runner.invoke(app, ["search", "--online", str(image_file)])
    assert result.exit_code == 0
    assert services.calls["search"] == 4
    assert services.calls["saucenao"] == 1


def test_missing_saucenao_key_is_visible(services, image_file, monkeypatch):
    monkeypatch.delenv("SAUCENAO_API_KEY")
    result = runner.invoke(app, ["search", "--online", str(image_file)])
    assert result.exit_code == 0
    assert "SauceNAO skipped" in result.output
    assert services.calls["saucenao"] == 0


def test_quota_depleted_stops_after_first_variant(services, image_file, fixture_json):
    services.replies["search"] = (402, fixture_json("search/tracemoe_quota_depleted.json"))
    result = runner.invoke(app, ["search", "--online", str(image_file)])
    assert result.exit_code == 0  # SauceNAO still answered
    assert services.calls["search"] == 1
    assert "quota" in result.output.lower()


def test_exit_1_when_no_service_answers(services, image_file, fixture_json):
    services.replies["search"] = (402, fixture_json("search/tracemoe_quota_depleted.json"))
    result = runner.invoke(app, ["search", "--online", str(image_file), "--no-saucenao"])
    assert result.exit_code == 1


def test_not_found_points_to_manual_links(services, image_file, fixture_json):
    weak = fixture_json("search/tracemoe_search.json")
    for item in weak["result"]:
        item["similarity"] = 0.5
    services.replies["search"] = (200, weak)
    result = runner.invoke(app, ["search", "--online", str(image_file), "--no-saucenao"])
    assert result.exit_code == 0
    assert "NOT FOUND" in result.output
    assert "https://ascii2d.net/" in result.output


def test_empty_crops_are_not_sent(services, tmp_path):
    dark = make_clean_image() * 0.03
    dark[::16] = [0.9, 0.2, 0.6]
    save_png(dark, tmp_path / "dark.png")
    result = runner.invoke(app, ["search", "--online", str(tmp_path / "dark.png"), "--no-saucenao"])
    assert result.exit_code == 0
    assert services.calls["search"] == 2  # full + grayscale; both crops skipped
    assert "least_filtered): skipped" in result.output


def test_source_url_gives_one_click_links(services, image_file):
    url = "https://i.pinimg.com/originals/aa/bb/cc/x.jpg"
    result = runner.invoke(app, ["search", "--online", str(image_file), "--source-url", url])
    assert result.exit_code == 0
    assert "https://ascii2d.net/search/url/https%3A%2F%2Fi.pinimg.com" in result.output


def test_bad_source_url_is_rejected(services, image_file):
    result = runner.invoke(app, ["search", "--online", str(image_file), "--source-url", "C:/x.jpg"])
    assert result.exit_code == 2
    assert services.calls["search"] == 0


def test_missing_image_file(services, tmp_path):
    result = runner.invoke(app, ["search", "--online", str(tmp_path / "nope.png")])
    assert result.exit_code == 2


def test_quota_command(services):
    result = runner.invoke(app, ["quota"])
    assert result.exit_code == 0, result.output
    assert "57/100" in result.output


def test_output_survives_a_non_utf8_console(monkeypatch):
    """Live check: on Thai Windows, piped output is cp874 and an anime title with 'é' crashed."""
    import io
    import sys

    from unfilter.cli import make_output_safe

    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp874"))
    make_output_safe()
    sys.stdout.write("Pokémon ポケモン ok\n")
    sys.stdout.flush()
    assert raw.getvalue().rstrip() == b"Pok?mon ???? ok"


def test_load_env_file(tmp_path):
    env_file = tmp_path / ".env"
    lines = ["# comment", "", "SAUCENAO_API_KEY = 'abc123'", 'TRACEMOE_API_KEY="q"']
    lines += ["ALREADY=new", "broken line"]
    env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    environ = {"ALREADY": "old"}
    load_env_file(env_file, environ)
    assert environ == {"ALREADY": "old", "SAUCENAO_API_KEY": "abc123", "TRACEMOE_API_KEY": "q"}
    load_env_file(tmp_path / "missing.env", environ)  # no file: no error
