"""`unfilter search` against the local frame index (offline, fake embedder, no GPU)."""

import json

import numpy as np
import pytest
from conftest import FakeEmbedder, needs_ffmpeg, pattern
from typer.testing import CliRunner

from unfilter.cli import app
from unfilter.io import save_png
from unfilter.search import _http, embed
from unfilter.search.local_index import LocalIndex

runner = CliRunner()


@pytest.fixture
def offline(monkeypatch, tmp_path):
    def no_network():
        raise AssertionError("local search must not create an HTTP client")

    monkeypatch.setattr(_http, "make_client", no_network)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "220")


@pytest.fixture
def fake(monkeypatch):
    model = FakeEmbedder()
    monkeypatch.setattr(embed, "Embedder", lambda: model)
    return model


@pytest.fixture
def indexed(anime_dir, tmp_path, fake):
    LocalIndex(tmp_path / "index").add_video(anime_dir / "show - 01.mp4", fake)
    return tmp_path / "index"


@pytest.fixture
def query(tmp_path):
    """Second 4 of the show, warm-tinted like a Pinterest edit."""
    edited = pattern(3).astype(np.float32) / 255 * np.array([1.0, 0.9, 0.8], dtype=np.float32)
    path = tmp_path / "edit.png"
    save_png(edited, path)
    return path


@needs_ffmpeg
def test_finds_the_scene_offline(offline, indexed, query, tmp_path):
    out = tmp_path / "out.json"
    result = runner.invoke(
        app, ["search", str(query), "--index-dir", str(indexed), "--json", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "FOUND" in result.output
    assert "show - 01.mp4 at 0:04" in result.output

    report = json.loads(out.read_text(encoding="utf-8"))
    best = report["local"]["scenes"][0]
    assert best["video"].endswith("show - 01.mp4")
    assert (best["time"], best["variant"]) == (4.0, "full")
    assert report["online"] is False

    (run_dir,) = (tmp_path / "runs").glob("*_search_edit")
    assert (run_dir / "06_local_match_1.png").is_file()  # query | matching frame, for the eye


def test_no_index_yet_says_how_to_build_one(offline, query, tmp_path, fake):
    result = runner.invoke(app, ["search", str(query), "--index-dir", str(tmp_path / "none")])
    assert result.exit_code == 0
    assert "unfilter index" in result.output
    assert fake.images == 0


@needs_ffmpeg
def test_no_local_flag_skips_the_index(offline, indexed, query, monkeypatch):
    def must_not_load():
        raise AssertionError("--no-local must not load the model")

    monkeypatch.setattr(embed, "Embedder", must_not_load)
    result = runner.invoke(app, ["search", str(query), "--index-dir", str(indexed), "--no-local"])
    assert result.exit_code == 0, result.output


@needs_ffmpeg
def test_missing_model_is_reported_not_fatal(offline, indexed, query, monkeypatch):
    def missing():
        raise embed.ModelMissing("run `uv run unfilter fetch-model` once")

    monkeypatch.setattr(embed, "Embedder", missing)
    result = runner.invoke(app, ["search", str(query), "--index-dir", str(indexed)])
    assert result.exit_code == 0
    assert "fetch-model" in result.output
