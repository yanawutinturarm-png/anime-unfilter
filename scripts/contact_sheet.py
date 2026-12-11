"""Contact sheet of a bench run: one row per saved sample, clean | filtered | restored |
diff x4 | lost pixels (red).

    uv run python scripts/contact_sheet.py runs/<ts>_bench

Writes <run_dir>/sheet.png and prints its path.
"""

import sys
from pathlib import Path

from unfilter.io import save_png
from unfilter.viz import restoration_sheet


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    run_dir = Path(sys.argv[1])
    samples = run_dir / "samples"
    if not any(samples.glob("*_clean.png")):
        print(f"no saved samples in {samples}")
        return 1
    out = run_dir / "sheet.png"
    save_png(restoration_sheet(samples), out)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
