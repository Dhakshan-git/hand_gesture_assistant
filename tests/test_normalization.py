"""Tests for scale-, rotation-, aspect-ratio-, and proportion-invariant normalization."""

from __future__ import annotations

import math

import pytest

from src.mathematics.geometry import estimate_hand_orientation, finger_extension_ratio
from src.mathematics.normalization import normalize_hand
from tests.fixtures import make_hand_landmarks


@pytest.mark.parametrize("scale", [0.10, 0.18, 0.25, 0.36])
def test_pinch_ratio_invariant_across_hand_sizes_and_distances(scale: float) -> None:
    open_lm = make_hand_landmarks("open_palm", scale=scale)
    pinch_lm = make_hand_landmarks("pinch_index", scale=scale, pinch_gap=0.06)
    open_n = normalize_hand(open_lm, aspect_ratio=4.0 / 3.0)
    pinch_n = normalize_hand(pinch_lm, aspect_ratio=4.0 / 3.0)

    assert open_n.thumb_index_ratio() > 0.70
    assert pinch_n.thumb_index_ratio() < 0.25


@pytest.mark.parametrize("finger_scale", [0.80, 1.0, 1.25])
def test_extension_ratio_invariant_across_finger_proportions(finger_scale: float) -> None:
    lm = make_hand_landmarks("open_palm", finger_scale=finger_scale)
    for finger in ("index", "middle", "ring", "pinky"):
        ratio = finger_extension_ratio(lm, finger, aspect_ratio=4.0 / 3.0)
        assert ratio > 0.90, f"{finger} ratio dropped with finger_scale={finger_scale}"


@pytest.mark.parametrize("aspect", [4.0 / 3.0, 16.0 / 9.0, 1.0])
def test_aspect_ratio_correction_consistency(aspect: float) -> None:
    lm_a = make_hand_landmarks("pinch_index", aspect_ratio=aspect, pinch_gap=0.08)
    n_a = normalize_hand(lm_a, aspect_ratio=aspect)
    lm_ref = make_hand_landmarks("pinch_index", aspect_ratio=1.0, pinch_gap=0.08)
    n_ref = normalize_hand(lm_ref, aspect_ratio=1.0)
    assert math.isclose(n_a.thumb_index_ratio(), n_ref.thumb_index_ratio(), rel_tol=0.03)


@pytest.mark.parametrize("roll_deg", [-45.0, -20.0, 0.0, 25.0, 50.0, 90.0])
def test_rotation_invariance_of_pinch_and_scale(roll_deg: float) -> None:
    lm0 = make_hand_landmarks("pinch_index", roll_deg=0.0, pinch_gap=0.08)
    lmr = make_hand_landmarks("pinch_index", roll_deg=roll_deg, pinch_gap=0.08)
    n0 = normalize_hand(lm0, aspect_ratio=4.0 / 3.0)
    nr = normalize_hand(lmr, aspect_ratio=4.0 / 3.0)

    assert math.isclose(n0.thumb_index_ratio(), nr.thumb_index_ratio(), rel_tol=0.05)
    assert math.isclose(n0.scale.reference_scale, nr.scale.reference_scale, rel_tol=0.05)


@pytest.mark.parametrize("handedness", ["Right", "Left"])
def test_left_and_right_hand_symmetry(handedness: str) -> None:
    open_lm = make_hand_landmarks("open_palm", handedness=handedness)
    pinch_lm = make_hand_landmarks("pinch_index", handedness=handedness, pinch_gap=0.06)
    open_n = normalize_hand(open_lm, handedness=handedness, aspect_ratio=4.0 / 3.0)
    pinch_n = normalize_hand(pinch_lm, handedness=handedness, aspect_ratio=4.0 / 3.0)

    assert open_n.extended_count() == 4
    assert pinch_n.thumb_index_ratio() < 0.25
    orient = estimate_hand_orientation(open_lm, handedness=handedness)
    assert abs(orient["roll_deg"]) < 15.0
