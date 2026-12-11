"""The package skeleton matches docs/PLAN.md section 6, and every module imports."""

import importlib
import pkgutil

import pytest

import unfilter

# Module layout from docs/PLAN.md section 6. Update this set when the plan changes.
PLANNED = {
    "unfilter.cli",
    "unfilter.io",
    "unfilter.report",
    "unfilter.pipeline",
    "unfilter.metrics",
    "unfilter.search.tracemoe",
    "unfilter.search.saucenao",
    "unfilter.search.links",
    "unfilter.search.variants",
    "unfilter.synth.filters",
    "unfilter.synth.chain",
    "unfilter.synth.presets",
    "unfilter.detect.fft_peaks",
    "unfilter.detect.channel_shift",
    "unfilter.detect.glitch_rows",
    "unfilter.detect.regions",
    "unfilter.detect.palette",
    "unfilter.inverse.denoise",
    "unfilter.inverse.align",
    "unfilter.inverse.notch",
    "unfilter.inverse.blend_invert",
    "unfilter.inverse.curves",
    "unfilter.inverse.color_transfer",
    "unfilter.generative.comfy_client",
    "unfilter.ui.app",
}

FOUND = sorted(m.name for m in pkgutil.walk_packages(unfilter.__path__, prefix="unfilter."))


def test_skeleton_matches_plan():
    missing = PLANNED - set(FOUND)
    assert not missing, f"modules from PLAN.md section 6 are missing: {sorted(missing)}"


@pytest.mark.parametrize("name", FOUND)
def test_module_imports(name):
    importlib.import_module(name)
