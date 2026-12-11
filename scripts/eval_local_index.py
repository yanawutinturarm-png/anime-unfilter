"""Measure the local frame index on YOUR videos and suggest the FOUND threshold.

    uv run python scripts/eval_local_index.py [--index-dir data/index] [--n 200] [--seed 0]

Takes random frames from indexed videos (grabbed at 720 px, like a screenshot), applies
Pinterest-style edits, searches them back and reports:
  - recall@1 / recall@5: is the true source (same file, within 10 s) the best / in the top 5?
    10 s, not 2: anime shots run for many seconds and a neighbouring frame of the same shot is
    still the right episode and moment for the credit.
  - the similarity of the best WRONG scene for every query: a FOUND threshold must sit above
    almost all of those, or the tool would credit the wrong episode.
Frames whose unedited copy also matches another place (another file or > 10 s away: opening,
ending, recap, flashback) are left out of the wrong-match statistics; matching there is fine.
Writes runs/<ts>_eval_local/report.md plus a few failure examples to look at.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from unfilter.io import save_png
from unfilter.search import rank_local_scenes, side_by_side
from unfilter.search.embed import Embedder
from unfilter.search.frames import FrameError, grab_frame
from unfilter.search.local_index import SAME_SOURCE_SECONDS, LocalIndex
from unfilter.search.variants import LUMA, make_variants

SCREENSHOT_HEIGHT = 720
REPEATED_SHOT = 0.97  # unedited frame this similar to another place = OP/ED/recap


def tint(img, rng):
    return img * rng.uniform(0.4, 1.0, 3).astype(np.float32)


def grayscale(img, rng):
    return np.repeat((img @ LUMA)[..., None], 3, axis=-1)


def square_crop(img, rng, low=0.6, high=0.95):
    h, w = img.shape[:2]
    side = int(h * rng.uniform(low, high))
    y, x = rng.integers(0, h - side + 1), rng.integers(0, w - side + 1)
    return img[y : y + side, x : x + side]


def tight_crop(img, rng):
    """Close-up like sample 2: a square about a third of the frame height."""
    return square_crop(img, rng, 0.3, 0.45)


def grain(img, rng):
    return np.clip(img + rng.normal(0, 0.04, img.shape).astype(np.float32), 0, 1)


def color_blocks(img, rng):
    """Mini 'eva_blocks': three axis-aligned rectangles, each tinted or desaturated."""
    out = img.copy()
    h, w = img.shape[:2]
    for _ in range(3):
        y0, x0 = rng.integers(0, h // 2), rng.integers(0, w // 2)
        y1, x1 = y0 + rng.integers(h // 4, h // 2), x0 + rng.integers(w // 4, w // 2)
        block = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = grayscale(block, rng) if rng.random() < 0.4 else tint(block, rng)
    return out


def combo(img, rng):
    return grain(tint(square_crop(img, rng), rng), rng)


EDITS = {
    "none": lambda img, rng: img,
    "tint": tint,
    "grayscale": grayscale,
    "square_crop": square_crop,
    "tight_crop": tight_crop,
    "grain": grain,
    "color_blocks": color_blocks,
    "crop+tint+grain": combo,
}


def search_scenes(index, model, img):
    variants = [v for v in make_variants(img.astype(np.float32))[0] if not v.skip]
    hits = index.search(model.embed([v.image for v in variants]), top_k=50)
    raw = [(v.name, hit) for v, found in zip(variants, hits, strict=True) for hit in found]
    return rank_local_scenes(raw)  # the product's own merge + margins


def is_true(scene, video, t) -> bool:
    return scene.hit.video == video and abs(scene.hit.time - t) <= SAME_SOURCE_SECONDS


def margin(scenes) -> float:
    """The product's margin of the best scene (see local_index.with_margins)."""
    return scenes[0].hit.margin


TARGET_PRECISION = 0.99  # at most 1 wrong credit in 100 FOUND


def precision_recall(found: np.ndarray, correct: np.ndarray) -> tuple[float, float]:
    hits = int((found & correct).sum())
    return (hits / found.sum() if found.sum() else 1.0), hits / max(len(correct), 1)


def sweep_lines(label, values, scores, correct) -> list[str]:
    lines = [f"| {label} | precision | recall |", "|---|---|---|"]
    for value in values:
        precision, recall = precision_recall(scores >= value, correct)
        lines.append(f"| {value:.2f} | {precision:.1%} | {recall:.1%} |")
    return lines


def best_rule(sims, margins, correct) -> tuple[float, float, float]:
    """(T, M, recall) of the rule sim >= T and margin >= M with precision >= target and the
    highest recall."""
    best = (1.0, 1.0, 0.0)
    for t in np.arange(0.60, 0.99, 0.01):
        for m in np.arange(0.0, 0.151, 0.005):
            found = (sims >= t) & (margins >= m)
            precision, recall = precision_recall(found, correct)
            if precision >= TARGET_PRECISION and found.sum() >= 20 and recall > best[2]:
                best = (float(t), float(m), recall)
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    index = LocalIndex(args.index_dir)
    if not index.exists():
        print(f"no index in {args.index_dir}: run `uv run unfilter index <folder>` first")
        return 1
    model = Embedder()
    rng = np.random.default_rng(args.seed)
    _, times, views, video_of, paths = index._load()
    full_rows = np.flatnonzero(views == 0)  # one row per kept frame
    picks = rng.choice(full_rows, size=min(args.n, len(full_rows)), replace=False)

    out_dir = Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_eval_local"
    # One record per (frame, edit): edit, top-1 similarity, top-1 correct?, margin, rank of truth
    records: list[tuple[str, float, bool, float, int | None]] = []
    examples: dict[str, list] = {name: [] for name in EDITS}
    repeated = skipped = 0
    for number, row in enumerate(picks, start=1):
        video, t = paths[video_of[row]], float(times[row])
        try:
            frame = grab_frame(video, t, height=SCREENSHOT_HEIGHT)
        except FrameError:
            skipped += 1
            continue
        others = [s for s in search_scenes(index, model, frame) if not is_true(s, video, t)]
        if others and others[0].hit.similarity >= REPEATED_SHOT:
            repeated += 1  # credits / OP / recap: the same picture really is elsewhere too
            continue
        for name, edit in EDITS.items():
            edited = edit(frame, np.random.default_rng([args.seed, number, len(name)]))
            scenes = search_scenes(index, model, edited)
            if not scenes:
                records.append((name, 0.0, False, 0.0, None))
                continue
            rank = next((i for i, sc in enumerate(scenes) if is_true(sc, video, t)), None)
            records.append((name, scenes[0].hit.similarity, rank == 0, margin(scenes), rank))
            if rank != 0 and len(examples[name]) < 3:
                examples[name].append((edited, scenes[0]))
        if number % 20 == 0:
            print(f"  {number}/{len(picks)} frames evaluated", flush=True)

    sims = np.array([r[1] for r in records])
    correct = np.array([r[2] for r in records])
    margins = np.array([r[3] for r in records])
    rule_t, rule_m, rule_recall = best_rule(sims, margins, correct)
    lines = [
        f"# Local index eval ({datetime.now():%Y-%m-%d %H:%M})",
        "",
        f"Index: {index.vector_count()} vectors from {len(index.videos)} videos. Frames tested: "
        f"{len(picks) - skipped - repeated} (+{repeated} repeated shots left out: credits, "
        f"OP/ED, recaps). {len(EDITS)} edits each = {len(records)} searches.",
        "",
        "## Per edit",
        "| edit | recall@1 | recall@5 | top-1 sim when right (median) | when wrong (median) |",
        "|---|---|---|---|---|",
    ]
    for name in EDITS:
        mine = [r for r in records if r[0] == name]
        n = max(len(mine), 1)
        right = [r[1] for r in mine if r[2]] or [np.nan]
        wrong = [r[1] for r in mine if not r[2]] or [np.nan]
        top5 = sum(r[4] is not None and r[4] < 5 for r in mine)
        lines.append(
            f"| {name} | {sum(r[2] for r in mine) / n:.0%} | {top5 / n:.0%} | "
            f"{np.nanmedian(right):.3f} | {np.nanmedian(wrong):.3f} |"
        )
    lines += ["", "## FOUND rule: top-1 similarity >= T (all edits pooled)"]
    lines += sweep_lines("T", np.arange(0.70, 0.99, 0.02), sims, correct)
    lines += ["", "## FOUND rule: margin over the best OTHER place >= M"]
    lines += sweep_lines("M", np.arange(0.0, 0.101, 0.01), margins, correct)
    lines += [
        "",
        f"**Best rule with >= {TARGET_PRECISION:.0%} precision: similarity >= {rule_t:.2f} and "
        f"margin >= {rule_m:.3f} -> finds {rule_recall:.0%} of all sources.**",
    ]
    for name, cases in examples.items():
        for k, (edited, scene) in enumerate(cases, start=1):
            try:
                match = grab_frame(scene.hit.video, scene.hit.time, height=360)
                save_png(side_by_side(edited, match), out_dir / f"fail_{name}_{k}.png")
            except FrameError:
                pass
    out_dir.mkdir(parents=True, exist_ok=True)
    report = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
