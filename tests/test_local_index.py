"""Local frame index with a fake embedder (no GPU): build, dedupe, incremental, search, CLI."""

import os

import numpy as np
import pytest
from conftest import FakeEmbedder, needs_ffmpeg, pattern
from typer.testing import CliRunner

from unfilter.cli import app
from unfilter.search import embed, local_index
from unfilter.search.local_index import LocalHit, LocalIndex, frame_views


def test_frame_views_for_landscape_and_portrait():
    landscape = np.zeros((72, 128, 3), dtype=np.float32)
    names = [name for name, _ in frame_views(landscape)]
    assert names == ["full", "left", "center", "right"]
    assert all(img.shape == (72, 72, 3) for name, img in frame_views(landscape)[1:])
    assert [name for name, _ in frame_views(np.zeros((100, 80, 3)))] == ["full"]


@needs_ffmpeg
def test_build_drops_held_frames_and_stores_vectors(anime_dir, tmp_path):
    index = LocalIndex(tmp_path / "index")
    stats = index.add_video(anime_dir / "show - 01.mp4", FakeEmbedder())
    assert (stats.frames, stats.kept, stats.vectors) == (6, 5, 20)  # t=3 repeats t=2
    assert index.exists()
    assert index.is_current(anime_dir / "show - 01.mp4")
    assert not any(p.suffix in (".png", ".jpg") for p in (tmp_path / "index").rglob("*"))


@needs_ffmpeg
def test_search_finds_the_right_second(anime_dir, tmp_path):
    fake = FakeEmbedder()
    LocalIndex(tmp_path / "index").add_video(anime_dir / "show - 01.mp4", fake)
    query = pattern(3).astype(np.float32) / 255 * np.array([1.0, 0.9, 0.8], dtype=np.float32)
    index = LocalIndex(tmp_path / "index")  # reload from disk
    (hits,) = index.search(fake.embed([query]), top_k=3)
    best = hits[0]
    assert best.video.endswith("show - 01.mp4")
    assert (best.time, best.view) == (4.0, "full")
    assert best.similarity > 0.95


@needs_ffmpeg
def test_changed_file_is_reindexed_in_place(anime_dir, tmp_path):
    video = anime_dir / "show - 01.mp4"
    index = LocalIndex(tmp_path / "index")
    index.add_video(video, FakeEmbedder())
    stat = video.stat()
    os.utime(video, (stat.st_atime, stat.st_mtime + 60))
    assert not index.is_current(video)
    index.add_video(video, FakeEmbedder())
    reloaded = LocalIndex(tmp_path / "index")
    assert reloaded.vector_count() == 20  # replaced, not duplicated


def test_empty_index(tmp_path):
    index = LocalIndex(tmp_path / "nothing")
    assert not index.exists()
    assert index.vector_count() == 0


def test_local_hit_credit():
    hit = LocalHit(video="D:/Anime/Show/Show - 03.mkv", time=755.3, view="center", similarity=0.93)
    assert hit.credit() == (
        "Show - 03.mkv at 12:35 (local file D:/Anime/Show/Show - 03.mkv), "
        "found in the local index, similarity 93.0%"
    )


runner = CliRunner()


@pytest.fixture
def fake_embedder(monkeypatch):
    fake = FakeEmbedder()
    monkeypatch.setattr(embed, "Embedder", lambda: fake)
    return fake


@needs_ffmpeg
def test_index_command_is_incremental(anime_dir, tmp_path, fake_embedder, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    (anime_dir / "broken.mkv").write_bytes(b"not a video")
    args = ["index", str(anime_dir), "--index-dir", str(tmp_path / "index")]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    assert "show - 01.mp4" in first.output
    assert "skipped broken.mkv" in first.output
    embedded = fake_embedder.images

    second = runner.invoke(app, args)
    assert second.exit_code == 0
    assert "1 already indexed" in second.output
    assert fake_embedder.images == embedded  # nothing re-embedded


def test_index_command_without_videos(tmp_path, fake_embedder):
    result = runner.invoke(app, ["index", str(tmp_path), "--index-dir", str(tmp_path / "i")])
    assert result.exit_code == 1
    assert "no video files" in result.output


@needs_ffmpeg
def test_index_command_without_model(anime_dir, tmp_path, monkeypatch):
    def missing():
        raise embed.ModelMissing("run `uv run unfilter fetch-model` once")

    monkeypatch.setattr(embed, "Embedder", missing)
    result = runner.invoke(app, ["index", str(anime_dir), "--index-dir", str(tmp_path / "i")])
    assert result.exit_code == 1
    assert "fetch-model" in result.output


def hit(video="ep1.mkv", time=100.0, similarity=0.9):
    return LocalHit(video=video, time=time, view="full", similarity=similarity)


def test_margin_is_measured_against_a_different_place():
    scenes = local_index.with_margins(
        [
            hit("ep1.mkv", 100.0, 0.90),
            hit("ep1.mkv", 106.0, 0.89),  # same shot (< 10 s away): not a rival
            hit("ep2.mkv", 100.0, 0.80),  # other file: the best rival
            hit("ep1.mkv", 300.0, 0.70),
        ]
    )
    assert scenes[0].margin == pytest.approx(0.10)
    assert scenes[2].margin == pytest.approx(-0.10)  # beaten by ep1 @100


def test_lonely_scene_margin_is_its_similarity():
    (only,) = local_index.with_margins([hit(similarity=0.9)])
    assert only.margin == pytest.approx(0.9)


@pytest.mark.parametrize(
    ("similarity", "margin", "tier"),
    [
        (0.90, 0.10, "found"),
        (0.80, 0.10, "probable"),
        (0.90, 0.05, "probable"),
        (0.95, 0.02, "low"),
        (0.70, -0.05, "low"),
    ],
)
def test_tiers(similarity, margin, tier):
    h = LocalHit("ep1.mkv", 1.0, "full", similarity, margin=margin)
    assert h.tier == tier
    assert h.found == (tier == "found")


def test_rule_constants_match_the_calibration():
    # docs/decisions.md ADR-003: >= 99% precision on 1392 edited real frames
    assert local_index.LOCAL_FOUND_SIMILARITY == 0.84
    assert local_index.LOCAL_FOUND_MARGIN == 0.08
    assert local_index.LOCAL_PROBABLE_MARGIN == 0.03


@needs_ffmpeg
@pytest.mark.gpu
def test_real_dinov2_index_runs_end_to_end(anime_dir, tmp_path):
    """Plumbing only. To DINOv2 every random color grid is 'the same kind of picture' (all
    frames score 0.976-0.989), so synthetic videos cannot measure retrieval accuracy; that is
    measured on real frames by scripts/eval_local_index.py."""
    try:
        model = embed.Embedder()
    except embed.ModelMissing as exc:
        pytest.skip(str(exc))
    index = LocalIndex(tmp_path / "index")
    stats = index.add_video(anime_dir / "show - 01.mp4", model)
    assert stats.vectors == 20
    (hits,) = index.search(model.embed([pattern(3).astype(np.float32) / 255]), top_k=20)
    assert len(hits) == 20
    assert {h.time for h in hits} == {0.0, 1.0, 2.0, 4.0, 5.0}
    assert all(-1.0 <= h.similarity <= 1.001 for h in hits)
    assert hits[0].similarity > 0.95  # its own frame is in the index
