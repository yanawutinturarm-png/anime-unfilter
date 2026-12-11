"""Round trip: clean -> synth.rgb_split -> detect + align -> ~clean (prompt 3.1).

20 anime-like fixtures, random shifts in [-8, 8] px for R and B; shifts must come back within
0.5 px and the picture within PSNR > 35 dB (outside the edge strip that is truly lost).
"""

import numpy as np
import pytest

from unfilter.detect import channel_shift
from unfilter.inverse import align
from unfilter.metrics import psnr
from unfilter.report import FilterReport
from unfilter.synth.filters import rgb_split
from unfilter.synth.samples import anime_test_image

SHIFT_TOLERANCE = 0.5  # px
MIN_PSNR = 35.0  # dB


@pytest.mark.parametrize("seed", range(20))
def test_round_trip(seed):
    clean = anime_test_image(256, 256, seed)
    split = rgb_split.apply(clean, np.random.default_rng(1000 + seed))  # random +-8 px shifts

    detection = channel_shift.detect(split.img)
    assert detection is not None and detection.confident
    for key in ("shift_r", "shift_b"):
        error = np.abs(np.array(detection.params[key]) - np.array(split.params[key]))
        assert error.max() <= SHIFT_TOLERANCE, (key, split.params[key], detection.params[key])

    report = FilterReport.empty(clean.shape).with_detection(detection)
    restored, report = align.apply(split.img, report)
    kept = ~(split.lost_mask | report.lost_info_mask)
    assert psnr(clean, restored, kept) > MIN_PSNR
    assert report.stages == ("align",)
