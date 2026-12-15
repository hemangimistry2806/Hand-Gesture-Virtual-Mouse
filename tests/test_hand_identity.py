"""Synthetic unit tests for private hand geometry and profile storage."""

import json
import math

import pytest

from controller import config
from controller.hand_identity import (
    FEATURE_COUNT,
    create_profile,
    create_profile_from_hand_features,
    delete_profile,
    extract_features,
    feature_distance,
    handedness_eligible,
    load_profile,
    match_score,
    match_score_features,
    profile_handednesses,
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


from controller.hand_identity import (
    CALIBRATION_VERSION,
    MATCH_CONFIDENT,
    MATCH_INVALID,
    MATCH_NONE,
    MATCH_UNCERTAIN,
    assess_enrollment_sample,
    create_profile_from_features,
    evaluate_detection_match,
    is_enrollment_consistent,
    load_calibration,
    resolve_threshold_policy,
    save_calibration,
)
from controller.hand_tracker import HandDetection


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


@pytest.mark.parametrize(
    "payload",
    [
        "{not json",
        "{}",
        json.dumps({"schema_version": 99, "handedness": "Left", "features": []}),
        json.dumps({"schema_version": 1, "handedness": "Both", "features": [[0.1] * 23] * 30}),
        json.dumps({"schema_version": 1, "handedness": "Left", "features": [[0.1] * 23] * 5}),
        json.dumps({"schema_version": 1, "handedness": "Left", "features": [[True] * 23] * 30}),
    ],
)
def test_corrupted_profiles_are_rejected(tmp_path, payload):
    path = tmp_path / "corrupt.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        load_profile(str(path))


def test_enrollment_sample_rejects_bad_framing_scale_side_and_edge_on_tilt():
    valid_hand = synthetic_hand(shift=(60, 40))
    ok, _, vec = assess_enrollment_sample(
        valid_hand, "Right", 0.95, expected_side="Right", frame_shape=(480, 640, 3)
    )
    assert ok and vec is not None

    # Wrong handedness
    ok_side, msg_side, _ = assess_enrollment_sample(valid_hand, "Left", 0.95, expected_side="Right")
    assert not ok_side and "Wrong hand" in msg_side

    # Too small palm
    tiny_hand = synthetic_hand(scale=0.1)
    ok_small, msg_small, _ = assess_enrollment_sample(tiny_hand, "Right", 0.95)
    assert not ok_small and "closer" in msg_small

    # Outside guide box
    off_center = synthetic_hand(shift=(420, 0))
    ok_box, msg_box, _ = assess_enrollment_sample(
        off_center, "Right", 0.95, frame_shape=(480, 640, 3)
    )
    assert not ok_box and "guide box" in msg_box

    # Edge-on aspect ratio > MAX_FRONTAL_PALM_ASPECT
    edge_on = synthetic_hand()
    edge_on[0] = [0, edge_on[9][1], edge_on[9][2] + 300]
    ok_edge, msg_edge, _ = assess_enrollment_sample(edge_on, "Right", 0.95)
    assert not ok_edge and "edge-on" in msg_edge


def test_enrollment_consistency_rejects_wildly_erratic_captures():
    base = list(extract_features(synthetic_hand()))
    erratic = [base[:] for _ in range(15)] + [
        [v + (0.8 if i % 2 == 0 else -0.4) for i, v in enumerate(base)]
        for _ in range(15)
    ]
    consistent, reason = is_enrollment_consistent(erratic, "Right")
    assert not consistent
    assert "inconsistent" in reason


def test_evaluate_detection_match_distinguishes_confident_uncertain_none_and_invalid():
    profile = create_profile([synthetic_hand()] * config.MIN_ENROLLMENT_SAMPLES, "Right")
    threshold, margin = 0.12, 0.04

    res_ok = evaluate_detection_match(
        profile, HandDetection(synthetic_hand(), "Right", 0.95), threshold, margin
    )
    assert res_ok.decision == MATCH_CONFIDENT

    res_unc = evaluate_detection_match(
        profile,
        HandDetection(synthetic_hand(), "Right", 0.95),
        threshold,
        margin,
        score_fn=lambda p, lm: 0.14,
    )
    assert res_unc.decision == MATCH_UNCERTAIN

    res_low_conf = evaluate_detection_match(
        profile, HandDetection(synthetic_hand(), "Right", 0.3), threshold, margin
    )
    assert res_low_conf.decision == MATCH_UNCERTAIN

    res_wrong_side = evaluate_detection_match(
        profile, HandDetection(synthetic_hand(), "Left", 0.95), threshold, margin
    )
    assert res_wrong_side.decision == MATCH_NONE

    res_far = evaluate_detection_match(
        profile,
        HandDetection(synthetic_hand(), "Right", 0.95),
        threshold,
        margin,
        score_fn=lambda p, lm: 0.35,
    )
    assert res_far.decision == MATCH_NONE

    res_invalid = evaluate_detection_match(
        profile, HandDetection([], "Right", 0.95), threshold, margin
    )
    assert res_invalid.decision == MATCH_INVALID


def test_profile_can_enroll_and_match_left_and_right_hand_templates():
    features = extract_features(synthetic_hand())
    left_features = [list(features) for _ in range(config.MIN_ENROLLMENT_SAMPLES)]
    right_features = [
        [value + (0.05 if index == 0 else 0.0) for index, value in enumerate(features)]
        for _ in range(config.MIN_ENROLLMENT_SAMPLES)
    ]
    profile = create_profile_from_hand_features(
        {"Left": left_features, "Right": right_features}
    )

    assert profile_handednesses(profile) == ("Right", "Left")
    assert match_score_features(profile, features, handedness="Left") == 0.0
    assert match_score_features(profile, right_features[0], handedness="Right") == 0.0
    assert handedness_eligible(profile, "Left", 0.95)
    assert handedness_eligible(profile, "Right", 0.95)


def test_threshold_policy_and_calibration_refuse_biometric_claims(tmp_path):
    profile = create_profile([synthetic_hand()] * config.MIN_ENROLLMENT_SAMPLES, "Right")
    cal_path = tmp_path / "cal.json"

    provisional = resolve_threshold_policy(profile, calibration_path=str(cal_path))
    assert provisional.source == "provisional"
    assert not provisional.validated
    assert config.PROVISIONAL_THRESHOLD_MIN <= provisional.accept_threshold <= config.PROVISIONAL_THRESHOLD_MAX

    bad_cal = {
        "schema_version": CALIBRATION_VERSION,
        "biometric_claim": True,
        "approved_for_private_control": True,
        "handedness": "Right",
        "threshold": 0.15,
        "uncertain_margin": 0.04,
        "validation_false_accept_rate": 0.02,
        "validation_false_reject_rate": 0.03,
        "validation_impostor_people": 4,
    }
    with pytest.raises(ValueError, match="biometric"):
        save_calibration(bad_cal, str(cal_path))

    good_cal = dict(bad_cal, biometric_claim=False)
    save_calibration(good_cal, str(cal_path))
    loaded = load_calibration(str(cal_path))
    assert loaded["threshold"] == 0.15

    calibrated = resolve_threshold_policy(profile, calibration_path=str(cal_path))
    assert calibrated.source == "calibrated"
    assert calibrated.validated is True
    assert calibrated.accept_threshold == 0.15
    assert calibrated.validation_far == 0.02
    assert calibrated.validation_frr == 0.03


def test_unstable_enrollment_tail_is_rejected_for_provisional_matching():
    from controller.hand_identity import (
        create_profile_from_features,
        is_enrollment_consistent,
        resolve_threshold_policy,
    )

    stable = list(extract_features(synthetic_hand()))
    samples = [list(stable) for _ in range(config.MIN_ENROLLMENT_SAMPLES)]
    # A noisy tail can leave the median looking fine while the 90th percentile
    # makes the provisional acceptance threshold unreasonably broad.
    for sample in samples[-5:]:
        sample[0] += 1.0

    profile = create_profile_from_features(samples, "Right")
    consistent, reason = is_enrollment_consistent(samples, "Right")
    assert not consistent
    assert "variation is too wide" in reason
    with pytest.raises(ValueError, match="re-enroll"):
        resolve_threshold_policy(profile)
