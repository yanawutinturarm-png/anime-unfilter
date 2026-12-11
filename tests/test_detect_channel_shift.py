"""channel_shift detector + align stage: absent, uncertain and clear cases."""

import json

import numpy as np
import pytest
from scipy import ndimage

from unfilter.detect import channel_shift
from unfilter.inverse import align
from unfilter.report import FilterReport
from unfilter.synth.filters import rgb_split
from unfilter.synth.samples import anime_test_image


def test_unsplit_picture_has_no_detection():
    assert channel_shift.detect(anime_test_image(256, 256, 1)) is None


def test_flat_picture_is_uncertain_and_align_does_nothing_but_say_so():
    flat = np.full((128, 128, 3), 0.4, dtype=np.float32)
    detection = channel_shift.detect(flat)
    assert detection is not None and not detection.confident
    report = FilterReport.empty(flat.shape).with_detection(detection)
    out, after = align.apply(flat, report)
    assert np.array_equal(out, flat)
    assert any("rgb_split" in note for note in after.notes)
    assert not after.lost_info_mask.any() and after.stages == ()


def test_clear_split_is_confident_and_json_safe():
    clean = anime_test_image(256, 256, 2)
    split = rgb_split.apply(
        clean, np.random.default_rng(0), shift_r=[5.0, -2.0], shift_b=[-4.0, 3.0]
    )
    detection = channel_shift.detect(split.img)
    assert detection.type == "rgb_split" and detection.confident and detection.mask is None
    json.dumps(detection.to_dict())


def test_align_without_a_detection_changes_nothing():
    img = anime_test_image(64, 64, 3)
    report = FilterReport.empty(img.shape)
    out, after = align.apply(img, report)
    assert np.array_equal(out, img) and after.stages == () and after.notes == ()


def test_align_marks_the_strip_it_cannot_fill():
    clean = anime_test_image(128, 128, 4)
    split = rgb_split.apply(clean, np.random.default_rng(0), shift_r=[6.0, 0.0], shift_b=[0.0, 0.0])
    report = FilterReport.empty(clean.shape).with_detection(channel_shift.detect(split.img))
    _, after = align.apply(split.img, report)
    assert after.lost_info_mask[:, -5:].all()  # red moved back left: its right edge is unknown
    assert not after.lost_info_mask[:, 10:-10].any()


@pytest.mark.parametrize("seed", [0, 6, 16])
def test_motion_blur_does_not_snap_the_shift_to_the_frame_border(seed):
    # Horizontal motion blur leaves few vertical edges. Without a border taper the frame's own
    # edge (it does not move with the channel) won and dx snapped to 0 at full confidence.
    blurred = ndimage.uniform_filter1d(anime_test_image(256, 256, seed), 31, axis=1)
    split = rgb_split.apply(
        blurred, np.random.default_rng(0), shift_r=[6.0, -2.0], shift_b=[-5.0, 3.0]
    )
    detection = channel_shift.detect(split.img)
    for key in ("shift_r", "shift_b"):
        assert np.allclose(detection.params[key], split.params[key], atol=0.5), key
