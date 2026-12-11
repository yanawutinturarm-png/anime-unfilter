"""Benchmark a restorer on synthetic samples of every preset.

    uv run python scripts/bench.py [--n 50] [--seed 0] [--restorer identity] [--keep 6]

Restorers (unfilter.evaluate.RESTORERS): identity; pipeline (told nothing, like `unfilter
restore IMG`); pipeline-told (a point in the part no edit covered: --untouched); pipeline-
reference (the whole source frame: --reference, what find-frame hands over).

Samples are random 256-512 px crops of data/clean/ frames run through each preset (same seed =
same samples, so runs are comparable). Writes runs/<ts>_bench/report.md, samples/ (the first
--keep per preset) and sheet.png (clean | filtered | restored | diff | lost).
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

from unfilter.cli import make_output_safe
from unfilter.evaluate import (
    IMAGE_SUFFIXES,
    RESTORERS,
    make_samples,
    report_markdown,
    run_one,
    save_sample,
    summarize,
    untouched_point,
)
from unfilter.io import save_png
from unfilter.synth.presets import PRESETS
from unfilter.viz import restoration_sheet


def main() -> int:
    make_output_safe()  # Thai Windows pipes are cp874: no crash on Δ or ·
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=50, help="samples per preset")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--restorer", choices=sorted(RESTORERS), default="identity")
    parser.add_argument("--clean-dir", type=Path, default=Path("data/clean"))
    parser.add_argument(
        "--keep", type=int, default=6, help="samples per preset saved for the sheet"
    )
    args = parser.parse_args()

    clean_files = [p for p in args.clean_dir.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
    source = f"{len(clean_files)} frames in {args.clean_dir}" if clean_files else "synthetic"
    run_dir = Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}_bench"
    restorer = RESTORERS[args.restorer]
    started = time.perf_counter()
    results, pointable = [], 0
    total = args.n * len(PRESETS)
    for count, sample in enumerate(make_samples(args.clean_dir, args.n, args.seed), start=1):
        if sample.preset == "eva_blocks":
            pointable += untouched_point(sample) is not None
        scored = run_one(sample, restorer)
        if sample.index < args.keep:
            save_sample(scored, run_dir / "samples")
        results.append(scored.light())
        if count % 25 == 0:
            print(f"  {count}/{total} samples", flush=True)

    meta = {
        "restorer": args.restorer,
        "n per preset": args.n,
        "seed": args.seed,
        "clean": source,
        "crops": "256-512 px",
        "eva_blocks crops with an untouched part (pipeline-told points there)": pointable,
        "wall time": f"{time.perf_counter() - started:.0f} s",
    }
    report = report_markdown(summarize(results), meta)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    save_png(restoration_sheet(run_dir / "samples"), run_dir / "sheet.png")
    print(report)
    print(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
