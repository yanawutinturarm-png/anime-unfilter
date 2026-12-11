"""Judge a fill workflow against the truth: holes cut in clean frames (generative/fill_bench).

    uv run python scripts/fill_bench.py --fill src/unfilter/generative/workflows/lama_api.json
        [--seeds 0 1 2] [--shapes band block] [--prompt TEXT]
        [--frames data/fill_bench] [--letters data/real/1000107874_textmask.png]

ComfyUI must be running. Frames: 1920 x 1080 PNGs from data/fill_bench (not committed: extract
a few from your episodes). Writes runs/<ts>_fill_bench_<workflow>/report.md, table.json and one
sheet per frame and shape, and prints the report. `--shapes gray` judges a colouring workflow: the
block keeps its lightness and loses only its colour; read delta E.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from unfilter.cli import make_output_safe
from unfilter.generative import comfy_client, fill_bench


def main() -> int:
    make_output_safe()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fill", type=Path, required=True, help="API-format workflow")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--shapes", nargs="+", default=list(fill_bench.SHAPES))
    parser.add_argument("--prompt", help="default: the text in the workflow's prompt node")
    parser.add_argument("--frames", type=Path, default=Path("data/fill_bench"))
    parser.add_argument("--letters", type=Path, default=Path("data/real/1000107874_textmask.png"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    frames = sorted(args.frames.glob("*.png"))
    if not frames:
        print(f"no clean frames (*.png) in {args.frames}")
        return 1
    try:
        workflow = comfy_client.load_workflow(args.fill)
    except comfy_client.ComfyError as exc:
        print(exc)
        return 1
    out_dir = args.runs_dir / f"{datetime.now():%Y%m%d-%H%M%S}_fill_bench_{args.fill.stem}"
    letters = args.letters if args.letters.exists() else None
    try:
        fill_bench.run(
            frames,
            workflow,
            args.fill.stem,
            comfy_client.ComfyClient(),
            out_dir,
            tuple(args.seeds),
            tuple(args.shapes),
            letters,
            args.prompt,
        )
    except RuntimeError as exc:
        print(exc)
        return 1
    print((out_dir / "report.md").read_text(encoding="utf-8"))
    print(out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
