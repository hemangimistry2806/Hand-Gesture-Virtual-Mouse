"""Hardware-free tests using explicitly synthetic landmark fixtures."""

import math
import importlib.util
from pathlib import Path

import pytest

from controller import config
from controller.gesture_engine import (
    ClickEdgeDetector,
    FistHoldTimer,
    LandmarkError,
    SmoothingState,
    control_point,
    finger_fold_states,
    is_fist,
    map_to_screen,
    thumb_is_folded,
    validate_landmarks,
)
from controller import gesture_engine

_REFERENCE_PATH = Path(__file__).with_name("reference_baseline.py")
_REFERENCE_SPEC = importlib.util.spec_from_file_location(
    "secure_sight_reference_baseline", _REFERENCE_PATH
)
reference_baseline = importlib.util.module_from_spec(_REFERENCE_SPEC)
_REFERENCE_SPEC.loader.exec_module(reference_baseline)


FINGERS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}


def synthetic_hand(folded=(), partial=(), thumb_folded=False, scale=1.0, angle=0.0):
    """Build a labeled synthetic 21-point hand; not recorded camera data."""
    points = {
        0: (0.5, 3.0),
        1: (-1.3, 0.6),
        2: (-1.7, 0.3),
        3: (-2.1, 0.0),
        4: (-3.0, -0.2) if not thumb_folded else (-0.8, -0.3),
    }
    mcp_x = {"index": -1.0, "middle": 0.0, "ring": 1.0, "pinky": 2.0}
    for name, ids in FINGERS.items():
        mcp_id, pip_id, dip_id, tip_id = ids
        x = mcp_x[name]
        if name in folded:
            points[mcp_id] = (x, 0.0)
            points[pip_id] = (x, -1.0)
            points[dip_id] = (x + 0.65, -1.0)
            points[tip_id] = (x + 0.25, -0.25)
        elif name in partial:
            points[mcp_id] = (x, 0.0)
            points[pip_id] = (x, -1.0)
            points[dip_id] = (x + 0.5, -1.5)
            points[tip_id] = (x + 0.7, -1.8)
        else:
            points[mcp_id] = (x, 0.0)
            points[pip_id] = (x, -1.0)
            points[dip_id] = (x, -2.0)
            points[tip_id] = (x, -3.0)
    points[17] = (2.0, 0.0)

    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)
    origin = (0.5, 3.0)
    transformed = []
    for landmark_id in range(21):
        x, y = points[landmark_id]
        dx, dy = (x - origin[0]) * scale, (y - origin[1]) * scale
        rotated_x = origin[0] + dx * cos_angle - dy * sin_angle
        rotated_y = origin[1] + dx * sin_angle + dy * cos_angle
        transformed.append([landmark_id, rotated_x + 100, rotated_y + 200])
    return transformed


def test_b1_original_thumb_rule_accepts_open_thumb_but_new_rule_rejects_fist():
    hand = synthetic_hand(folded=FINGERS.keys(), thumb_folded=False)
    assert reference_baseline.original_thumb_folded(hand) is True
    assert reference_baseline.original_is_fist(hand) is True
    for candidate in config.FOLD_DETECTION_CANDIDATES:
        assert is_fist(hand, candidate) is False


@pytest.mark.parametrize("angle", [0.0, math.pi, math.radians(47)])
@pytest.mark.parametrize("scale", [0.55, 1.0, 1.8])
@pytest.mark.parametrize("candidate", config.FOLD_DETECTION_CANDIDATES)
def test_b2_candidates_distinguish_synthetic_open_and_folded_hands(angle, scale, candidate):
    open_hand = synthetic_hand(angle=angle, scale=scale)
    folded_hand = synthetic_hand(
        folded=FINGERS.keys(), thumb_folded=True, angle=angle, scale=scale
    )
    assert is_fist(open_hand, candidate) is False
    assert is_fist(folded_hand, candidate) is True


def test_b2_original_y_rule_misclassifies_synthetic_downward_open_hand():
    downward_open = synthetic_hand(angle=math.pi)
    assert reference_baseline.original_is_fist(downward_open) is True
    for candidate in config.FOLD_DETECTION_CANDIDATES:
        assert is_fist(downward_open, candidate) is False


def test_b2_partial_flexion_is_exposed_for_candidate_comparison():
    partially_folded = synthetic_hand(
        folded=("middle", "ring", "pinky"), partial=("index",), thumb_folded=True
    )
    angle_states = finger_fold_states(partially_folded, "joint_angle")
    distance_states = finger_fold_states(partially_folded, "relative_distance")
    # Synthetic fixture demonstrates that candidate assumptions differ; it
    # does not establish which classification is correct for real hands.
    assert angle_states["index"] is True
    assert distance_states["index"] is False
    assert is_fist(partially_folded, "joint_angle") is True
    assert is_fist(partially_folded, "relative_distance") is False


def test_control_point_follows_index_fingertip():
    hand = synthetic_hand()
    hand[8] = [8, 20, 21]
    hand[12] = [12, 25, 28]
    assert control_point(hand) == (20, 21)


@pytest.mark.parametrize("angle", [0.0, math.pi, math.radians(67)])
@pytest.mark.parametrize("scale", [0.4, 1.0, 3.5])
def test_b1_thumb_rule_alone_is_stable_under_synthetic_rotation_and_scale(angle, scale):
    extended = synthetic_hand(angle=angle, scale=scale)
    folded = synthetic_hand(thumb_folded=True, angle=angle, scale=scale)
    assert thumb_is_folded(extended) is False
    assert thumb_is_folded(folded) is True


def test_landmark_validator_requires_complete_unique_finite_points():
    valid = synthetic_hand()
    assert len(validate_landmarks(valid)) == 21

    duplicate = synthetic_hand()
    duplicate[20] = [19, duplicate[20][1], duplicate[20][2]]
    nan_point = synthetic_hand()
    nan_point[8][1] = float("nan")
    infinite_point = synthetic_hand()
    infinite_point[9][2] = float("inf")

    for malformed in (valid[:20], None, [], duplicate, nan_point, infinite_point):
        with pytest.raises(LandmarkError):
            validate_landmarks(malformed)
        with pytest.raises(LandmarkError):
            is_fist(malformed)
        with pytest.raises(LandmarkError):
            control_point(malformed)


def test_degenerate_palm_width_raises_landmark_error():
    hand = synthetic_hand()
    hand[17] = [17, hand[5][1] + config.MIN_PALM_WIDTH_PX / 2, hand[5][2]]
    with pytest.raises(LandmarkError, match="palm width"):
        is_fist(hand)


def test_finger_landmark_mapping_is_immutable():
    with pytest.raises(TypeError):
        gesture_engine._FINGERS["index"] = (1, 2, 3, 4)


@pytest.mark.parametrize(
    "x,y",
    [(-50, -20), (100, 100), (320, 240), (540, 380), (900, 700)],
)
def test_mapping_matches_frozen_np_interp_behavior_including_clamping(x, y):
    assert map_to_screen(x, y, 1920, 1080) == reference_baseline.original_map_float(
        x, y, 1920, 1080
    )


def test_mapping_preserves_float_rounding_before_integer_truncation():
    interpolated_x, _ = reference_baseline.original_map_float(320, 240, 1920, 1080)
    assert interpolated_x < 960.0
    assert int(interpolated_x) == 959
    mapped = map_to_screen(320, 240, 1920, 1080)
    assert mapped[0] == interpolated_x
    assert isinstance(mapped[0], float)
    assert int(mapped[0]) == int(interpolated_x)


def test_private_control_margin_expands_control_area_to_30px():
    assert config.PRIVATE_CONTROL_MARGIN == 30
    assert map_to_screen(
        30, 30, 1919, 1079, frame_margin=config.PRIVATE_CONTROL_MARGIN
    ) == (0.0, 0.0)
    assert map_to_screen(
        610, 450, 1919, 1079, frame_margin=config.PRIVATE_CONTROL_MARGIN
    ) == (1919.0, 1079.0)


def test_smoothing_matches_baseline_step_after_b9_seed_and_jitter_filter():
    smoother = SmoothingState()
    first = smoother.update(800.0, 300.0)
    assert first == (800, 300)
    assert smoother.previous == (800.0, 300.0)

    # A 5-pixel move is ignored by the original strict > 5 jitter test.
    output = smoother.update(803.0, 304.0)
    assert output is None
    assert smoother.previous == (800.0, 300.0)

    target = (1000.0, 440.0)
    expected_output, expected_state = reference_baseline.original_smoothing_step(
        800.0, 300.0, *target
    )
    assert smoother.update(*target) == expected_output
    assert smoother.previous == expected_state


def test_b9_frozen_original_sweeps_from_zero_but_new_logic_seeds_first_position():
    target = (900.0, 500.0)
    original_output, original_state = reference_baseline.original_smoothing_step(
        0.0, 0.0, *target
    )
    smoother = SmoothingState()
    assert smoother.update(*target) == (900, 500)
    assert smoother.previous == target
    assert original_output != (900, 500)
    assert original_state != target


def test_b9_hand_loss_does_not_reseed_smoothing():
    smoother = SmoothingState()
    smoother.update(500, 500)
    previous = smoother.previous
    # Missing-hand frames are represented by no update call.
    assert smoother.previous == previous
    expected, expected_state = reference_baseline.original_smoothing_step(
        previous[0], previous[1], 700, 500
    )
    assert smoother.update(700, 500) == expected
    assert smoother.previous == expected_state


def test_b3_hand_loss_resets_fist_hold_timer_unlike_original():
    old_start, old_holding = reference_baseline.original_fist_timer_update(
        None, False, True, True, 10.0
    )
    old_start, old_holding = reference_baseline.original_fist_timer_update(
        old_start, old_holding, False, False, 100.0
    )
    assert (old_start, old_holding) == (10.0, True)
    old_start, old_holding = reference_baseline.original_fist_timer_update(
        old_start, old_holding, True, True, 101.0
    )
    assert old_start == 10.0

    timer = FistHoldTimer()
    assert timer.update(True, True, 10.0) == 0.0
    assert timer.update(False, False, 100.0) is None
    assert timer.started_at is None
    assert timer.update(True, True, 101.0) == 0.0


def test_b3_non_fist_pose_resets_fist_timer():
    timer = FistHoldTimer()
    assert timer.update(True, True, 1.0) == 0.0
    assert timer.update(True, False, 1.4) is None
    assert timer.update(True, True, 2.0) == 0.0


def test_b3_repeated_timestamps_are_valid_and_decreasing_timestamps_are_rejected():
    timer = FistHoldTimer()
    assert timer.update(True, True, 4.0) == 0.0
    assert timer.update(True, True, 4.0) == 0.0
    with pytest.raises(ValueError, match="non-decreasing"):
        timer.update(True, True, 3.9)
    assert timer.started_at == 4.0
    assert timer.update(True, True, 4.5) == 0.5


def test_b3_long_gap_without_absence_event_is_not_inferred():
    timer = FistHoldTimer()
    assert timer.update(True, True, 10.0) == 0.0
    # A caller must report absence every frame; gap policy remains open.
    assert timer.update(True, True, 100.0) == 90.0


def test_b7_original_repeats_held_pinch_but_new_engine_emits_one_edge():
    detector = ClickEdgeDetector()
    original_1 = reference_baseline.original_click(30, 100)
    original_2 = reference_baseline.original_click(30, 100)
    assert original_1 == original_2 == "left"
    assert detector.update(30, 100) == (True, False)
    assert detector.update(30, 100) == (False, False)
    assert detector.update(51, 100) == (False, False)
    assert detector.update(30, 100) == (True, False)


def test_b7_left_priority_suppresses_right_until_right_releases_and_represses():
    detector = ClickEdgeDetector()
    assert detector.update(30, 30) == (True, False)
    # Left releases, but right remains held: no delayed right click.
    assert detector.update(51, 30) == (False, False)
    assert detector.update(60, 30) == (False, False)
    # Right must independently cross its release threshold, then press again.
    assert detector.update(60, 51) == (False, False)
    assert detector.update(60, 30) == (False, True)


def test_b7_click_edges_are_independent_when_not_suppressed():
    detector = ClickEdgeDetector()
    assert detector.update(100, 30) == (False, True)
    assert detector.update(30, 100) == (True, False)


def test_b7_activation_and_release_thresholds_are_strict():
    detector = ClickEdgeDetector()
    assert detector.update(40, 100) == (False, False)
    assert detector.update(39, 100) == (True, False)


def test_b7_pinch_thresholds_scale_with_palm_size():
    detector = ClickEdgeDetector()
    # A larger hand image gets a proportionally larger activation boundary.
    assert detector.update(50, 100, palm_width=150) == (True, False)
    assert detector.update(70, 100, palm_width=150) == (False, False)
    # It re-arms only after crossing the matching scaled release boundary.
    assert detector.update(95, 100, palm_width=150) == (False, False)
    assert detector.update(50, 100, palm_width=150) == (True, False)
    assert detector.update(50, 100) == (False, False)
    assert detector.update(40, 100) == (False, False)
    assert detector.update(51, 100) == (False, False)
    assert detector.update(39, 100) == (True, False)


def test_b7_more_responsive_scale_aware_pinch_activation_and_release():
    detector = ClickEdgeDetector()
    palm_width = 100.0
    activation, release = detector._thresholds(palm_width)
    assert activation == palm_width * config.CLICK_PINCH_ACTIVATION_PALM_RATIO
    assert release == palm_width * config.CLICK_PINCH_RELEASE_PALM_RATIO
    assert detector.update(activation, 100, palm_width) == (False, False)
    assert detector.update(activation - 1, 100, palm_width) == (True, False)
    assert detector.update(release, 100, palm_width) == (False, False)
    assert detector.update(release + 1, 100, palm_width) == (False, False)
    assert detector.update(activation - 1, 100, palm_width) == (True, False)


def test_b7_held_right_pinch_emits_one_click():
    detector = ClickEdgeDetector()
    assert detector.update(100, 30) == (False, True)
    assert detector.update(100, 30) == (False, False)
    assert detector.update(100, 30) == (False, False)


def test_b7_hand_appearing_already_pinching_emits_one_edge():
    detector = ClickEdgeDetector()
    assert detector.update(25, 100) == (True, False)
    assert detector.update(25, 100) == (False, False)


def test_b7_reset_rearms_and_clears_both_pinch_states():
    detector = ClickEdgeDetector()
    assert detector.update(100, 25) == (False, True)
    detector.reset()
    assert detector.update(100, 25) == (False, True)


def test_b7_seed_without_click_blocks_stale_pinch_until_released():
    detector = ClickEdgeDetector()
    detector.seed_without_click(25, 100)
    assert detector.update(25, 100) == (False, False)
    assert detector.update(60, 100) == (False, False)
    assert detector.update(25, 100) == (True, False)


def test_import_boundary_blocks_optional_hardware_packages():
    import subprocess
    import sys

    script = r"""
import builtins
blocked = {"cv2", "mediapipe", "pyautogui", "numpy"}
original_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split(".", 1)[0] in blocked:
        raise AssertionError("forbidden import: " + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded
import controller.config
import controller.gesture_engine
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
