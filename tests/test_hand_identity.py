"""Synthetic unit tests for private hand geometry and profile storage."""

import json
import math

import pytest

from controller import config
from controller.hand_identity import (
    FEATURE_COUNT,
    create_profile,
    delete_profile,
    extract_features,
    feature_distance,
    handedness_eligible,
    load_profile,
    match_score,
    save_profile,
)


def synthetic_hand(scale=1.0, angle=0.0, shift=(0.0, 0.0)):
    points = []
    cosine, sine = math.cos(angle), math.sin(angle)
    for landmark_id in range(21):
        x = 100.0 + landmark_id * 5.0
        y = 120.0 + landmark_id * 3.0
        x, y = x * scale, y * scale
        points.append([
            landmark_id,
            shift[0] + cosine * x - sine * y,
            shift[1] + sine * x + cosine * y,
        ])
    return points


def test_feature_vector_is_finite_and_scale_and_in_plane_rotation_normalized():
    baseline = extract_features(synthetic_hand())
    changed = extract_features(
        synthetic_hand(scale=2.4, angle=1.1, shift=(300.0, -80.0))
    )
    assert len(baseline) == FEATURE_COUNT == 23
    assert all(math.isfinite(value) for value in baseline)
    assert feature_distance(baseline, changed) < 1e-12


def test_profile_requires_many_samples_and_one_stable_handedness():
    with pytest.raises(ValueError, match="at least"):
        create_profile([synthetic_hand()] * (config.MIN_ENROLLMENT_SAMPLES - 1), "Right")
    profile = create_profile([synthetic_hand()] * config.MIN_ENROLLMENT_SAMPLES, "Right")
    assert profile["handedness"] == "Right"
    assert len(profile["features"]) == config.MIN_ENROLLMENT_SAMPLES
    assert all(len(vector) == FEATURE_COUNT for vector in profile["features"])


def test_comparison_score_and_handedness_filter_fail_closed():
    profile = create_profile([synthetic_hand()] * config.MIN_ENROLLMENT_SAMPLES, "Right")
    assert match_score(profile, synthetic_hand(scale=1.8, angle=0.4)) < 1e-12
    assert handedness_eligible(profile, "Right", 0.95)
    assert not handedness_eligible(profile, "Left", 0.99)
    assert not handedness_eligible(profile, "Right", 0.2)
    assert feature_distance(extract_features(synthetic_hand()),
                            extract_features(synthetic_hand(shift=(2, 4)))) == 0


def test_profile_round_trip_contains_derived_numbers_only(tmp_path):
    profile = create_profile([synthetic_hand()] * config.MIN_ENROLLMENT_SAMPLES, "Left")
    destination = tmp_path / "profile.json"
    save_profile(profile, str(destination))
    restored = load_profile(str(destination))
    serialized = json.loads(destination.read_text(encoding="utf-8"))
    assert restored == profile
    assert set(serialized) == {"schema_version", "handedness", "features"}
    assert "landmarks" not in serialized and "image" not in serialized
    assert delete_profile(str(destination))
    assert not delete_profile(str(destination))
