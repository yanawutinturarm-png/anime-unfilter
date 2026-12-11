"""Benchmark machinery on tiny synthetic samples (no data/clean needed)."""

import json

import numpy as np
from conftest import make_clean_image

from unfilter import evaluate
from unfilter.io import save_png
from unfilter.synth.presets import PRESETS
from unfilter.viz import restoration_sheet

SMALL = {"low": 64, "high": 64}


def samples(tmp_path, n=2, seed=0):
    return list(evaluate.make_samples(tmp_path / "empty", n=n, seed=seed, **SMALL))


def test_synthetic_fallback_and_determinism(tmp_path):
    first, again = samples(tmp_path), samples(tmp_path)
    assert [s.preset for s in first] == [p for p in PRESETS for _ in range(2)]
    assert all(s.source == "synthetic" and s.clean.shape == (64, 64, 3) for s in first)
    assert all(np.array_equal(a.filtered, b.filtered) for a, b in zip(first, again, strict=True))


def test_clean_frames_are_cropped_square(tmp_path):
    save_png(make_clean_image(120, 200), tmp_path / "frame.png")
    crops = list(evaluate.make_samples(tmp_path, n=3, seed=1, low=64, high=100))
    assert all(s.source == "frame.png" for s in crops)
    assert all(
        s.clean.shape[0] == s.clean.shape[1] and 64 <= s.clean.shape[0] <= 100 for s in crops
    )


def test_identity_restorer_scores_the_filtered_image(tmp_path):
    scored = [evaluate.run_one(s, evaluate.RESTORERS["identity"]) for s in samples(tmp_path)]
    assert all(np.array_equal(r.restored, r.sample.filtered) for r in scored)
    assert all("kept" in r.metrics and "lost" in r.metrics for r in scored)


def test_summary_caps_psnr_and_mvp_check(tmp_path):
    batch = samples(tmp_path, n=3)
    oracle = [evaluate.score(s, s.clean) for s in batch]  # perfect restorer
    summary = evaluate.summarize(oracle)
    assert summary["eva_blocks"]["n"] == 3
    assert summary["eva_blocks"]["kept"]["psnr"] == evaluate.PSNR_CAP  # +inf capped
    assert evaluate.mvp_check(summary)["pass"]

    baseline = evaluate.summarize([evaluate.score(s, s.filtered) for s in batch])
    assert not evaluate.mvp_check(baseline)["pass"]  # doing nothing must not pass


def test_report_markdown(tmp_path):
    summary = evaluate.summarize([evaluate.score(s, s.filtered) for s in samples(tmp_path)])
    text = evaluate.report_markdown(summary, {"restorer": "identity", "n": 2, "seed": 0})
    assert "| preset |" in text and "identity" in text
    for preset in PRESETS:
        assert preset in text
    assert "MVP" in text and "FAIL" in text


def test_saved_samples_make_a_sheet(tmp_path):
    scored = evaluate.score(samples(tmp_path, n=1)[0], samples(tmp_path, n=1)[0].filtered)
    folder = tmp_path / "run" / "samples"
    evaluate.save_sample(scored, folder)
    names = sorted(p.name for p in folder.iterdir())
    assert names == [
        "eva_blocks_000_clean.png",
        "eva_blocks_000_filtered.png",
        "eva_blocks_000_lost.png",
        "eva_blocks_000_restored.png",
        "eva_blocks_000_steps.json",
    ]
    assert json.loads((folder / "eva_blocks_000_steps.json").read_text())[-1]["filter"] == "jpeg"
    sheet = restoration_sheet(folder)
    assert sheet.dtype == np.float32 and sheet.shape[2] == 3


def _sample_with(steps, size=100):
    clean = make_clean_image(size, size)
    lost = np.zeros((size, size), dtype=bool)
    return evaluate.Sample("eva_blocks", 0, "synthetic", clean, clean, lost, steps)


def test_untouched_point_lies_deep_in_the_part_no_edit_covered():
    left = {"filter": "blend_overlay", "params": {"box": [0.0, 0.0, 0.5, 1.0], "mode": "multiply"}}
    grainy = {"filter": "grain", "params": {"sigma": 0.02}}  # whole picture: not a block
    x, y = evaluate.untouched_point(_sample_with([left, grainy]))
    assert 60 <= x <= 90 and 10 <= y <= 90
    right = {"filter": "blend_overlay", "params": {"box": [0.5, 0.0, 1.0, 1.0], "mode": "screen"}}
    assert evaluate.untouched_point(_sample_with([left, grainy, right])) is None


def test_told_and_reference_restorers_hand_the_pipeline_their_hints(tmp_path, monkeypatch):
    frame = make_clean_image(120, 200)
    save_png(frame, tmp_path / "frame.png")
    (sample,) = evaluate.make_samples(
        tmp_path, n=1, seed=1, presets=["eva_blocks"], low=64, high=100
    )
    seen = {}

    def fake_run(img, **options):
        seen.update(options)
        return img, None

    monkeypatch.setattr(evaluate.pipeline, "run", fake_run)
    evaluate.RESTORERS["pipeline-told"](sample)
    assert seen["untouched"] == evaluate.untouched_point(sample)
    evaluate.RESTORERS["pipeline-reference"](sample)
    assert seen["reference"].shape == frame.shape  # the whole source frame, as find-frame gives


def test_with_the_source_as_reference_the_clean_picture_comes_back(tmp_path):
    batch = evaluate.make_samples(
        tmp_path / "empty", n=2, seed=3, presets=["eva_blocks"], low=160, high=160
    )
    for sample in batch:
        scored = evaluate.run_one(sample, evaluate.RESTORERS["pipeline-reference"])
        assert scored.metrics["kept"]["psnr"] > 30
