"""Detection and FilterReport: what pipeline stages pass along."""

import json

import numpy as np
import pytest

from unfilter.report import CONFIDENT, Detection, FilterReport


def det(confidence=0.9, kind="rgb_split", **params):
    return Detection(kind, params or {"shift_r": [1.0, 0.0]}, confidence)


def test_empty_report():
    report = FilterReport.empty((4, 6))
    assert report.shape == (4, 6)
    assert report.lost_info_mask.shape == (4, 6) and not report.lost_info_mask.any()
    assert report.detections == () and report.notes == () and report.stages == ()


def test_reports_are_never_changed_in_place():
    first = FilterReport.empty((4, 6))
    second = first.with_detection(det()).with_note("hi").with_stage("align")
    assert first.detections == () and first.notes == () and first.stages == ()
    assert len(second.detections) == 1 and second.notes == ("hi",) and second.stages == ("align",)


def test_find_returns_the_most_confident_of_a_type():
    report = FilterReport.empty((4, 6)).with_detection(det(0.4)).with_detection(det(0.8))
    report = report.with_detection(det(0.99, kind="halftone"))
    assert report.find("rgb_split").confidence == 0.8
    assert report.find("glitch_bars") is None


def test_lost_masks_add_up_and_must_match_the_shape():
    a = np.zeros((4, 6), dtype=bool)
    a[0] = True
    b = np.zeros((4, 6), dtype=bool)
    b[:, 0] = True
    report = FilterReport.empty((4, 6)).with_lost(a).with_lost(b)
    assert report.lost_info_mask.sum() == 6 + 4 - 1
    with pytest.raises(ValueError):
        report.with_lost(np.zeros((5, 6), dtype=bool))


def test_confidence_threshold():
    assert det(CONFIDENT).confident and not det(CONFIDENT - 0.01).confident


def test_to_dict_is_json():
    mask = np.zeros((4, 6), dtype=bool)
    mask[:2] = True
    report = FilterReport.empty((4, 6)).with_detection(
        Detection("grayscale_region", {"box": [0, 0, 1, 0.5]}, 0.7, mask)
    )
    data = json.loads(json.dumps(report.to_dict()))
    assert data["shape"] == [4, 6]
    assert data["detections"][0]["mask_coverage"] == pytest.approx(0.5)
    assert data["lost_share"] == 0.0
