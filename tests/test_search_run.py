"""Merging trace.moe hits from several variants into scenes."""

from dataclasses import replace

from unfilter.search import merge_scenes
from unfilter.search.tracemoe import TraceMoeHit

BASE = TraceMoeHit(
    anilist_id=1,
    title="Example",
    is_adult=False,
    episode="3",
    start=100.0,
    at=101.0,
    end=102.0,
    duration=1400.0,
    similarity=0.9,
    filename="ep03.mkv",
    image_url="",
    video_url="",
)


def test_same_scene_from_two_variants_is_merged_best_first():
    raw = [
        ("grayscale", replace(BASE, similarity=0.85, at=101.5)),
        ("full", replace(BASE, similarity=0.95)),
    ]
    (scene,) = merge_scenes(raw)
    assert scene.variant == "full"
    assert scene.hit.similarity == 0.95
    assert scene.also_found_by == ["grayscale"]


def test_different_episode_or_far_timestamp_stays_separate():
    raw = [
        ("full", BASE),
        ("full", replace(BASE, episode="4", similarity=0.8)),
        ("center", replace(BASE, at=200.0, similarity=0.7)),
        ("center", replace(BASE, anilist_id=2, similarity=0.6)),
    ]
    scenes = merge_scenes(raw)
    assert [s.hit.similarity for s in scenes] == [0.9, 0.8, 0.7, 0.6]
    assert all(s.also_found_by == [] for s in scenes)


def test_same_variant_twice_is_not_listed_as_also_found():
    raw = [("full", BASE), ("full", replace(BASE, at=101.2, similarity=0.5))]
    (scene,) = merge_scenes(raw)
    assert scene.also_found_by == []
