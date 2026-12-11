"""Benchmark machinery: synthetic samples per preset -> restorer -> metrics -> report.md.

A sample = a random square crop of a clean frame (data/clean/, or a synthetic picture when
that folder is empty) run through one preset. A restorer maps the sample's filtered image back:
"identity" is the do-nothing baseline every restorer must beat, "pipeline" the Phase 3 stages
built so far (pipeline.run) told nothing, as `unfilter restore IMG` is. The documented uses
with a hint: "pipeline-told" gets a point deep in the part no edit covered (`--untouched X Y`,
none when every part was edited), "pipeline-reference" the whole source frame (`--reference`,
what `unfilter find-frame` hands over).
"""

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage

from unfilter import pipeline
from unfilter.io import load_image, save_png
from unfilter.metrics import PSNR_CAP, region_report
from unfilter.synth.base import box_slices
from unfilter.synth.presets import PRESETS
from unfilter.synth.samples import clean_test_image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
WHOLE_PICTURE = ("grain", "jpeg")  # filters that cover everything: no part is spared by them
MIN_UNTOUCHED = 500  # px: a smaller spared part is not something to point at
# MVP pass criteria, docs/PLAN.md section 7 (eva_blocks, invertible = "kept" region).
MVP_DE_MEAN, MVP_PSNR = 3.0, 32.0
METRICS = ("psnr", "ssim", "de_mean", "de_p95")


@dataclass(frozen=True)
class Sample:
    preset: str
    index: int
    source: str  # clean file name, or "synthetic"
    clean: np.ndarray
    filtered: np.ndarray
    lost_mask: np.ndarray
    steps: list[dict]
    frame: str | None = None  # path of the whole source frame the crop came from


def untouched_point(sample: Sample) -> tuple[int, int] | None:
    """(x, y) deepest inside the part no edit box covered (what the owner would point at with
    `--untouched`), or None when every part was edited."""
    spared = np.ones(sample.clean.shape[:2], dtype=bool)
    for step in sample.steps:
        box = step["params"].get("box")
        if box is not None and step["filter"] not in WHOLE_PICTURE:
            rows, cols = box_slices(box, spared.shape)
            spared[rows, cols] = False
    if spared.sum() < MIN_UNTOUCHED:
        return None
    # the picture's own border counts as an edge too: the owner points at the middle of it
    depth = ndimage.distance_transform_edt(np.pad(spared, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(depth)), depth.shape)
    return int(x), int(y)


def source_frame(sample: Sample) -> np.ndarray:
    """The whole frame the sample was cut from (a synthetic sample: its clean picture)."""
    return sample.clean if sample.frame is None else load_image(Path(sample.frame))


Restorer = Callable[[Sample], np.ndarray]
RESTORERS: dict[str, Restorer] = {
    "identity": lambda sample: sample.filtered,
    "pipeline": lambda sample: pipeline.run(sample.filtered)[0],
    "pipeline-told": lambda sample: pipeline.run(
        sample.filtered, untouched=untouched_point(sample)
    )[0],
    "pipeline-reference": lambda sample: pipeline.run(
        sample.filtered, reference=source_frame(sample)
    )[0],
}


@dataclass(frozen=True)
class Scored:
    sample: Sample
    restored: np.ndarray
    seconds: float  # restorer time
    metrics: dict  # metrics.region_report

    @property
    def preset(self) -> str:
        return self.sample.preset

    @property
    def lost_share(self) -> float:
        return float(self.sample.lost_mask.mean())

    def light(self) -> "Result":
        """The numbers only, without the images (a 150-sample bench would not fit in RAM)."""
        return Result(self.preset, self.sample.index, self.seconds, self.lost_share, self.metrics)


@dataclass(frozen=True)
class Result:
    preset: str
    index: int
    seconds: float
    lost_share: float
    metrics: dict


def random_square(img: np.ndarray, rng: np.random.Generator, low: int, high: int) -> np.ndarray:
    height, width = img.shape[:2]
    biggest = min(high, height, width)
    side = int(rng.integers(min(low, biggest), biggest + 1))
    y, x = int(rng.integers(0, height - side + 1)), int(rng.integers(0, width - side + 1))
    return img[y : y + side, x : x + side].copy()


def make_samples(
    clean_dir: str | Path,
    n: int,
    seed: int = 0,
    presets: list[str] | None = None,
    low: int = 256,
    high: int = 512,
) -> Iterator[Sample]:
    """`n` samples per preset, reproducible from `seed` (random crops 256-512 px by default)."""
    folder = Path(clean_dir)
    sources = sorted(p for p in folder.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    rng = np.random.default_rng(seed)
    for preset in presets or list(PRESETS):
        for index in range(n):
            frame = None
            if sources:
                path = sources[int(rng.integers(len(sources)))]
                clean, source = random_square(load_image(path), rng, low, high), path.name
                frame = str(path)
            else:
                side = int(rng.integers(low, high + 1))
                clean = clean_test_image(side, side, seed=int(rng.integers(0, 2**31 - 1)))
                source = "synthetic"
            result = PRESETS[preset](clean, rng)
            steps = result.steps
            yield Sample(preset, index, source, clean, result.img, result.lost_mask, steps, frame)


def score(sample: Sample, restored: np.ndarray, seconds: float = 0.0) -> Scored:
    return Scored(
        sample, restored, seconds, region_report(sample.clean, restored, sample.lost_mask)
    )


def run_one(sample: Sample, restorer: Restorer) -> Scored:
    start = time.perf_counter()
    restored = restorer(sample)
    return score(sample, restored, time.perf_counter() - start)


def summarize(scored: list[Scored] | list[Result]) -> dict:
    """Per preset: n, mean restorer seconds, mean lost share, mean metrics per region."""
    summary = {}
    for preset in dict.fromkeys(s.preset for s in scored):
        mine = [s for s in scored if s.preset == preset]
        entry = {
            "n": len(mine),
            "seconds": float(np.mean([s.seconds for s in mine])),
            "lost_share": float(np.mean([s.lost_share for s in mine])),
        }
        for region in ("kept", "lost"):
            parts = [s.metrics[region] for s in mine if s.metrics[region] is not None]
            if not parts:
                entry[region] = None
                continue
            entry[region] = {
                key: float(
                    np.mean([min(p[key], PSNR_CAP) if key == "psnr" else p[key] for p in parts])
                )
                for key in METRICS
            }
            entry[region]["samples"] = len(parts)
        summary[preset] = entry
    return summary


def mvp_check(summary: dict) -> dict:
    """PLAN section 7 colour criteria on eva_blocks' invertible ("kept") region."""
    kept = (summary.get("eva_blocks") or {}).get("kept")
    if kept is None:
        return {"pass": False, "reason": "no eva_blocks samples"}
    de_ok, psnr_ok = kept["de_mean"] < MVP_DE_MEAN, kept["psnr"] > MVP_PSNR
    return {
        "de_mean": kept["de_mean"],
        "psnr": kept["psnr"],
        "de_ok": de_ok,
        "psnr_ok": psnr_ok,
        "pass": de_ok and psnr_ok,
    }


def _verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def report_markdown(summary: dict, meta: dict) -> str:
    lines = [
        f"# Benchmark ({datetime.now():%Y-%m-%d %H:%M})",
        "",
        "  ·  ".join(f"{k}: {v}" for k, v in meta.items()),
        "",
        "| preset | n | region | share | PSNR dB | SSIM | ΔE00 mean | ΔE00 p95 | s / image |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for preset, entry in summary.items():
        shares = {"kept": 1 - entry["lost_share"], "lost": entry["lost_share"]}
        for region in ("kept", "lost"):
            m = entry[region]
            if m is None:
                lines.append(f"| {preset} | {entry['n']} | {region} | 0% | – | – | – | – | – |")
                continue
            lines.append(
                f"| {preset} | {entry['n']} | {region} | {shares[region]:.0%} | {m['psnr']:.2f} | "
                f"{m['ssim']:.3f} | {m['de_mean']:.2f} | {m['de_p95']:.2f} | "
                f"{entry['seconds']:.3f} |"
            )
    check = mvp_check(summary)
    lines += ["", "## MVP check (docs/PLAN.md §7, eva_blocks, invertible = kept region)"]
    if "reason" in check:
        lines.append(f"- not run: {check['reason']}")
    else:
        lines += [
            f"- ΔE00 mean < {MVP_DE_MEAN:g}: {check['de_mean']:.2f} → {_verdict(check['de_ok'])}",
            f"- PSNR > {MVP_PSNR:g} dB: {check['psnr']:.2f} → {_verdict(check['psnr_ok'])}",
            f"- **Overall: {_verdict(check['pass'])}** (block edges ≥ 90% and 1024 px < 10 s are "
            "checked once the Phase 3 pipeline exists)",
        ]
    return "\n".join(lines) + "\n"


def save_sample(scored: Scored, folder: Path) -> None:
    """clean / filtered / restored / lost PNGs + steps.json, for contact sheets."""
    s = scored.sample
    prefix = folder / f"{s.preset}_{s.index:03d}"
    save_png(s.clean, f"{prefix}_clean.png")
    save_png(s.filtered, f"{prefix}_filtered.png")
    save_png(scored.restored, f"{prefix}_restored.png")
    save_png(np.repeat(s.lost_mask[..., None].astype(np.float32), 3, axis=-1), f"{prefix}_lost.png")
    Path(f"{prefix}_steps.json").write_text(json.dumps(s.steps, indent=1), encoding="utf-8")
