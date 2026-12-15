"""Synthetic tests for fail-closed private hand selection and continuity."""

import pytest
from controller import config
from controller.hand_identity import create_profile
from controller.hand_tracker import HandDetection
from controller import private_mode
from controller.private_mode import PrivateHandGate


def synthetic_hand(offset=0.0):
    return [[landmark_id, 100 + landmark_id * 5 + offset,
             120 + landmark_id * 3 + offset]
            for landmark_id in range(21)]


def make_profile():
    return create_profile([synthetic_hand()] * config.MIN_ENROLLMENT_SAMPLES, "Right")


def detected(hand=None, label="Right", confidence=0.95):
    return HandDetection(synthetic_hand() if hand is None else hand, label, confidence)


def test_gate_requires_three_consecutive_valid_frames_before_control():
    gate, profile, candidate = PrivateHandGate(), make_profile(), detected()
    assert gate.update(profile, [candidate], 0.001) is None
    assert gate.update(profile, [candidate], 0.001) is None
    assert gate.update(profile, [candidate], 0.001) == candidate
    assert gate.tracking


def test_dual_enrolled_hands_can_switch_sides_only_after_three_match_recovery():
    from controller.hand_identity import create_profile_from_hand_features, extract_features

    left_hand = synthetic_hand()
    right_hand = synthetic_hand(offset=20.0)
    features = {
        "Left": [extract_features(left_hand)] * config.MIN_ENROLLMENT_SAMPLES,
        "Right": [extract_features(right_hand)] * config.MIN_ENROLLMENT_SAMPLES,
    }
    profile = create_profile_from_hand_features(features)
    gate = PrivateHandGate()

    for _ in range(3):
        result = gate.evaluate(
            profile, [detected(right_hand, label="Right")], 0.001
        )
    assert result.mouse_allowed

    # Changing to the other enrolled hand breaks continuity and re-verifies.
    result = gate.evaluate(profile, [detected(left_hand, label="Left")], 0.001)
    assert not result.mouse_allowed
    assert result.gate_state == "VERIFYING"
    assert result.streak == 1
    gate.evaluate(profile, [detected(left_hand, label="Left")], 0.001)
    result = gate.evaluate(profile, [detected(left_hand, label="Left")], 0.001)
    assert result.mouse_allowed
    assert result.selected.handedness == "Left"


def test_reenrolling_second_hand_preserves_existing_side_template(monkeypatch):
    from controller.hand_identity import (
        create_profile_from_hand_features,
        extract_features,
        profile_handednesses,
    )

    old_samples = [extract_features(_open_palm_hand())] * config.MIN_ENROLLMENT_SAMPLES
    existing = create_profile_from_hand_features({"Right": old_samples})
    new_samples = [extract_features(_open_palm_hand(shift=(140.0, 100.0)))] * config.MIN_ENROLLMENT_SAMPLES
    monkeypatch.setattr(
        private_mode, "is_enrollment_consistent", lambda samples, side: (True, "")
    )

    profile, reason, _ = private_mode._build_enrolled_profile(
        {"Left": new_samples}, existing_profile=existing
    )

    assert reason == ""
    assert profile_handednesses(profile) == ("Right", "Left")
    assert profile["features"] == existing["features"]


def test_continuity_tracks_unique_nearby_hand_without_reverifying_each_frame(monkeypatch):
    gate, profile, candidate = PrivateHandGate(), make_profile(), detected()
    for _ in range(3):
        gate.update(profile, [candidate], 0.001)
    assert gate.tracking

    def unexpected_reverification(*args, **kwargs):
        raise AssertionError("stable continuity should not re-run template matching")

    monkeypatch.setattr(
        "controller.hand_identity.match_score_features", unexpected_reverification
    )
    assert gate.update(profile, [candidate], 0.001) == candidate


def test_gate_suspends_on_absence_then_reverifies_for_three_frames():
    gate, profile, candidate = PrivateHandGate(), make_profile(), detected()
    for _ in range(3):
        gate.update(profile, [candidate], 0.001)
    assert gate.update(profile, [], 0.001) is None
    assert not gate.tracking
    assert gate.update(profile, [candidate], 0.001) is None
    assert gate.update(profile, [candidate], 0.001) is None
    assert gate.update(profile, [candidate], 0.001) == candidate


def test_wrong_side_low_confidence_and_ambiguous_matches_fail_closed():
    gate, profile = PrivateHandGate(), make_profile()
    assert gate.update(profile, [detected(label="Left")], 0.001) is None
    assert gate.update(profile, [detected(confidence=0.2)], 0.001) is None
    assert gate.update(profile, [detected(), detected()], 0.001) is None
    assert not gate.tracking


def test_gate_does_not_switch_to_a_distant_hand_without_reverification():
    gate, profile, candidate = PrivateHandGate(), make_profile(), detected()
    for _ in range(3):
        gate.update(profile, [candidate], 0.001)
    distant = detected(synthetic_hand(offset=500))
    assert gate.update(profile, [distant], 0.001) is None
    assert not gate.tracking


def test_private_mode_uses_unvalidated_provisional_policy_by_default():
    assert config.PRIVATE_MODE_ENABLED is True
    assert config.PRIVATE_MATCH_THRESHOLD is None


def test_saved_profile_with_unusable_provisional_spread_requests_reenrollment(monkeypatch):
    from controller.hand_identity import create_profile_from_features, extract_features

    stable = list(extract_features(_open_palm_hand()))
    samples = [list(stable) for _ in range(config.MIN_ENROLLMENT_SAMPLES)]
    for sample in samples[-5:]:
        sample[0] += 1.0
    invalid_profile = create_profile_from_features(samples, "Right")
    monkeypatch.setattr(
        private_mode.hand_identity, "load_profile", lambda: invalid_profile
    )

    profile, notice = private_mode._load_initial_profile()
    assert profile is None
    assert "re-enroll" in notice


class _FakeCV2:
    FONT_HERSHEY_SIMPLEX = 0

    def __init__(self, keys=()):
        self.keys = list(keys)
        self.text = []
        self.closed = False
        self.rectangles = []
        self.circles = []

    def putText(self, frame, text, *args):
        self.text.append(text)
        return frame

    def rectangle(self, frame, pt1, pt2, *args):
        self.rectangles.append((pt1, pt2))
        return frame

    def circle(self, frame, center, *args):
        self.circles.append(center)
        return frame

    def imshow(self, *args):
        return None

    def namedWindow(self, *args):
        return None

    def waitKey(self, delay):
        return self.keys.pop(0) if self.keys else ord("q")

    def destroyAllWindows(self):
        self.closed = True


class _FakeFrame:
    shape = (480, 640, 3)


class _FakeCamera:
    def __init__(self, reads=None, **kwargs):
        self.reads = list(reads) if reads is not None else None
        self.released = False
        self.reopens = 0

    def read(self):
        if self.reads is not None:
            result = self.reads.pop(0) if self.reads else (True, _FakeFrame())
            if isinstance(result, Exception):
                raise result
            return result
        return True, _FakeFrame()

    def reopen(self):
        self.reopens += 1
        return False

    def release(self):
        self.released = True


class _FakeTracker:
    def __init__(self, frames_detections):
        self.frames_detections = list(frames_detections)
        self.closed = False

    def process_detections_with_frame(self, frame):
        detections = self.frames_detections.pop(0) if self.frames_detections else []
        return frame, detections

    def close(self):
        self.closed = True


class _FakeMouse:
    def __init__(self, fail_on=None):
        self.actions = []
        self.fail_on = fail_on

    def screen_size(self):
        return (1920, 1080)

    def move(self, x, y):
        self.actions.append(("move", x, y))
        if self.fail_on == "move":
            from controller.mouse_executor import MouseExecutionError
            raise MouseExecutionError("move failed")

    def click(self, button):
        self.actions.append(("click", button))
        if self.fail_on == "click":
            from controller.mouse_executor import MouseExecutionError
            raise MouseExecutionError("click failed")


def _open_palm_hand(shift=(120.0, 100.0), scale=1.0, pinch=None):
    """Build an open frontal hand inside the 640x480 guide box."""
    pts = {
        0: (100.0, 220.0),
        1: (70.0, 195.0),
        2: (52.0, 165.0),
        3: (40.0, 140.0),
        4: (28.0, 115.0),
        5: (72.0, 120.0),
        6: (72.0, 82.0),
        7: (72.0, 52.0),
        8: (72.0, 24.0),
        9: (96.0, 114.0),
        10: (96.0, 72.0),
        11: (96.0, 40.0),
        12: (96.0, 10.0),
        13: (120.0, 120.0),
        14: (120.0, 82.0),
        15: (120.0, 52.0),
        16: (120.0, 26.0),
        17: (142.0, 130.0),
        18: (144.0, 100.0),
        19: (146.0, 78.0),
        20: (148.0, 58.0),
    }
    if pinch == "left":
        # Realistic thumb-index pinch without touching middle tip (12)
        pts[3] = (50.0, 90.0)
        pts[4] = (64.0, 42.0)
        pts[7] = (68.0, 52.0)
        pts[8] = (66.0, 38.0)
    elif pinch == "right":
        # Realistic thumb-middle pinch far from index tip (8)
        pts[3] = (72.0, 96.0)
        pts[4] = (92.0, 40.0)
        pts[8] = (54.0, 22.0)
        pts[11] = (96.0, 46.0)
        pts[12] = (95.0, 34.0)
    return [
        [i, int(round(shift[0] + pts[i][0] * scale)), int(round(shift[1] + pts[i][1] * scale))]
        for i in range(21)
    ]


def _impostor_hand(shift=(120.0, 100.0)):
    lm = _open_palm_hand(shift=shift)
    # Distort palm width and finger proportions strongly to represent another hand
    for idx in (5, 6, 7, 8):
        lm[idx][1] -= 35
    for idx in (17, 18, 19, 20):
        lm[idx][1] += 40
    for idx in (8, 12, 16, 20):
        lm[idx][2] -= 45
    return lm


def test_private_session_never_constructs_mouse_executor_while_disabled(monkeypatch):
    resources = {}
    cv2 = _FakeCV2(keys=[ord("q")])

    class Cam(_FakeCamera):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            resources["camera"] = self

    class Trk(_FakeTracker):
        def __init__(self, **kwargs):
            super().__init__([[detected()]])
            resources["tracker"] = self

    monkeypatch.setattr(config, "PRIVATE_MODE_ENABLED", False)
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv2)
    monkeypatch.setattr(private_mode, "Camera", Cam)
    monkeypatch.setattr(private_mode, "HandTracker", Trk)
    monkeypatch.setattr("controller.hand_identity.load_profile", lambda: make_profile())
    monkeypatch.setattr(
        private_mode,
        "MouseExecutor",
        lambda: (_ for _ in ()).throw(AssertionError("mouse must stay disabled")),
    )

    assert private_mode.run_private_session() == 0
    assert any("Private control disabled" in text for text in cv2.text)
    assert cv2.closed
    assert resources["camera"].released
    assert resources["tracker"].closed


def test_gate_evaluate_distinguishes_decisions_uncertainty_multi_hand_and_impostor():
    from controller.hand_identity import (
        MATCH_AMBIGUOUS,
        MATCH_CONFIDENT,
        MATCH_INVALID,
        MATCH_NONE,
        MATCH_UNCERTAIN,
        create_profile,
    )

    enrolled_lm = _open_palm_hand()
    profile = create_profile([enrolled_lm] * config.MIN_ENROLLMENT_SAMPLES, "Right")
    gate = PrivateHandGate()

    # Empty -> INVALID / SUSPENDED
    res_empty = gate.evaluate(profile, [], 0.12, uncertain_margin=0.04)
    assert res_empty.decision == MATCH_INVALID and not res_empty.mouse_allowed

    # Uncertain band -> resets streak
    assert gate.evaluate(profile, [HandDetection(enrolled_lm, "Right", 0.95)], 0.12, 0.04).streak == 1
    slightly_shifted = _open_palm_hand()
    slightly_shifted[8][2] += 18  # nudge into uncertain/different score if scored via monkeypatch? Let's use real impostor/uncertain
    res_low_conf = gate.evaluate(profile, [HandDetection(enrolled_lm, "Right", 0.35)], 0.12, 0.04)
    assert res_low_conf.decision == MATCH_UNCERTAIN and res_low_conf.streak == 0

    # Two identical hands -> AMBIGUOUS
    res_amb = gate.evaluate(
        profile,
        [HandDetection(enrolled_lm, "Right", 0.95), HandDetection(enrolled_lm, "Right", 0.95)],
        0.12,
        0.04,
    )
    assert res_amb.decision == MATCH_AMBIGUOUS and not res_amb.mouse_allowed

    # Three consecutive confident matches -> ACTIVE
    for idx in range(2):
        step = gate.evaluate(profile, [HandDetection(enrolled_lm, "Right", 0.95)], 0.12, 0.04)
        assert not step.mouse_allowed and step.gate_state == "VERIFYING" and step.streak == idx + 1
    active = gate.evaluate(profile, [HandDetection(enrolled_lm, "Right", 0.95)], 0.12, 0.04)
    assert active.mouse_allowed and active.gate_state == "ACTIVE" and active.decision == MATCH_CONFIDENT

    # Second same-side hand enters during active tracking -> suspends immediately
    amb_active = gate.evaluate(
        profile,
        [HandDetection(enrolled_lm, "Right", 0.95), HandDetection(enrolled_lm, "Right", 0.95)],
        0.12,
        0.04,
    )
    assert not amb_active.mouse_allowed and amb_active.decision == MATCH_AMBIGUOUS

    # Enrolled hand disappears and impostor hand stays -> impostor is rejected
    imp_res = gate.evaluate(profile, [HandDetection(_impostor_hand(), "Right", 0.95)], 0.12, 0.04)
    assert imp_res.decision == MATCH_NONE and not imp_res.mouse_allowed and not gate.tracking


def test_private_session_enrolls_verifies_clicks_moves_and_renders_debug(tmp_path, monkeypatch):
    profile_path = tmp_path / "hand_profile.json"
    cal_path = tmp_path / "cal.json"
    monkeypatch.setattr(config, "PRIVATE_PROFILE_PATH", profile_path)
    monkeypatch.setattr(config, "PRIVATE_CALIBRATION_PATH", cal_path)
    monkeypatch.setattr(config, "ENROLLMENT_FRAME_STRIDE", 1)

    open_h = _open_palm_hand(shift=(120.0, 100.0))
    moved_h = _open_palm_hand(shift=(180.0, 130.0))
    left_pinch_h = _open_palm_hand(shift=(180.0, 130.0), pinch="left")
    right_pinch_h = _open_palm_hand(shift=(180.0, 130.0), pinch="right")

    # Both hands enroll together for 30 frames + 3 verify frames
    # (3rd activates & seeds smoother)
    # + 1 moved frame + 1 left pinch + 1 open release + 1 right pinch
    detections_seq = (
        [[HandDetection(open_h, "Right", 0.95), HandDetection(open_h, "Left", 0.95)]]
        * config.MIN_ENROLLMENT_SAMPLES
        + [[HandDetection(open_h, "Right", 0.95)]] * 3
        + [[HandDetection(moved_h, "Right", 0.95)]]
        + [[HandDetection(left_pinch_h, "Right", 0.95)]]
        + [[HandDetection(moved_h, "Right", 0.95)]]
        + [[HandDetection(right_pinch_h, "Right", 0.95)]]
    )
    # Enrollment auto-saves once both side templates have enough samples.
    keys = [-1] * (len(detections_seq) - 2) + [ord("x"), ord("q")]
    cv2 = _FakeCV2(keys=keys)
    mouse = _FakeMouse()

    monkeypatch.setitem(__import__("sys").modules, "cv2", cv2)
    monkeypatch.setattr(private_mode, "Camera", _FakeCamera)
    monkeypatch.setattr(private_mode, "HandTracker", lambda **kw: _FakeTracker(detections_seq))
    monkeypatch.setattr(private_mode, "MouseExecutor", lambda: mouse)

    assert private_mode.run_private_session() == 0
    assert profile_path.exists()
    from controller.hand_identity import load_profile, profile_handednesses
    assert set(profile_handednesses(load_profile(str(profile_path)))) == {"Left", "Right"}
    assert any(a[0] == "move" for a in mouse.actions)
    assert ("click", "left") in mouse.actions
    assert ("click", "right") in mouse.actions
    assert any("Gate: ACTIVE" in t for t in cv2.text)
    assert any("Decision: confident_match" in t for t in cv2.text)
    assert any("Provisional (unvalidated" in t for t in cv2.text)


def test_private_enrollment_can_store_both_anatomical_hands(tmp_path, monkeypatch):
    from controller.hand_identity import load_profile, profile_handednesses

    profile_path = tmp_path / "both_hands.json"
    monkeypatch.setattr(config, "PRIVATE_PROFILE_PATH", profile_path)
    monkeypatch.setattr(config, "PRIVATE_CALIBRATION_PATH", tmp_path / "cal.json")
    monkeypatch.setattr(config, "ENROLLMENT_FRAME_STRIDE", 1)
    right = _open_palm_hand()
    left = _open_palm_hand(shift=(190.0, 100.0))
    moved_left = _open_palm_hand(shift=(230.0, 130.0))
    frames = (
        [[HandDetection(right, "Right", 0.95), HandDetection(left, "Left", 0.95)]]
        * config.MIN_ENROLLMENT_SAMPLES
        + [[HandDetection(left, "Left", 0.95)]] * 3
        + [[HandDetection(moved_left, "Left", 0.95)]]
    )
    cv2 = _FakeCV2(keys=[-1] * (len(frames) - 1) + [ord("q")])
    mouse = _FakeMouse()
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv2)
    monkeypatch.setattr(private_mode, "Camera", _FakeCamera)
    monkeypatch.setattr(private_mode, "HandTracker", lambda **kw: _FakeTracker(frames))
    monkeypatch.setattr(private_mode, "MouseExecutor", lambda: mouse)

    assert private_mode.run_private_session() == 0
    profile = load_profile(str(profile_path))
    assert set(profile_handednesses(profile)) == {"Left", "Right"}
    assert any(action[0] == "move" for action in mouse.actions)
    assert any("Enrolled 2 hand(s)" in text for text in cv2.text)


def test_private_session_corrupted_profile_cancel_reenroll_and_delete(tmp_path, monkeypatch):
    profile_path = tmp_path / "hand_profile.json"
    cal_path = tmp_path / "cal.json"
    profile_path.write_text("{corrupt json", encoding="utf-8")
    monkeypatch.setattr(config, "PRIVATE_PROFILE_PATH", profile_path)
    monkeypatch.setattr(config, "PRIVATE_CALIBRATION_PATH", cal_path)

    # First run: corrupted profile triggers enrollment warning cleanly
    cv2_1 = _FakeCV2(keys=[ord("q")])
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv2_1)
    monkeypatch.setattr(private_mode, "Camera", _FakeCamera)
    monkeypatch.setattr(private_mode, "HandTracker", lambda **kw: _FakeTracker([[]]))
    monkeypatch.setattr(private_mode, "MouseExecutor", lambda: _FakeMouse())
    assert private_mode.run_private_session() == 0
    assert any("Corrupted profile" in t for t in cv2_1.text)

    # Second run: valid profile -> press E (re-enroll), C (cancel), D (delete), Q (quit)
    from controller.hand_identity import create_profile, save_profile

    save_profile(create_profile([_open_palm_hand()] * config.MIN_ENROLLMENT_SAMPLES, "Right"), str(profile_path))
    cv2_2 = _FakeCV2(keys=[ord("e"), ord("c"), ord("d"), ord("q")])
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv2_2)
    monkeypatch.setattr(private_mode, "HandTracker", lambda **kw: _FakeTracker([[], [], [], []]))
    assert private_mode.run_private_session() == 0
    assert not profile_path.exists()
    assert any("Profile deleted" in t for t in cv2_2.text)


def test_private_session_blocks_mouse_on_impostor_and_suppresses_stale_pinch_on_resume(
    tmp_path, monkeypatch
):
    from controller.hand_identity import create_profile, save_profile

    profile_path = tmp_path / "hand_profile.json"
    cal_path = tmp_path / "cal.json"
    monkeypatch.setattr(config, "PRIVATE_PROFILE_PATH", profile_path)
    monkeypatch.setattr(config, "PRIVATE_CALIBRATION_PATH", cal_path)
    monkeypatch.setattr(config, "PRIVATE_MATCH_THRESHOLD", 0.20)

    open_h = _open_palm_hand()
    left_pinch_h = _open_palm_hand(pinch="left")
    imp_h = _impostor_hand()
    save_profile(create_profile([open_h] * config.MIN_ENROLLMENT_SAMPLES, "Right"), str(profile_path))

    # Frames 1-3 verify, frame 4 impostor suspends (0 actions),
    # frames 5-7 re-verify while frame 7 is already pinched -> stale click blocked!
    # frame 8 release, frame 9 intentional pinch -> left click succeeds!
    detections_seq = [
        [HandDetection(open_h, "Right", 0.95)],
        [HandDetection(open_h, "Right", 0.95)],
        [HandDetection(open_h, "Right", 0.95)],
        [HandDetection(imp_h, "Right", 0.95)],
        [HandDetection(open_h, "Right", 0.95)],
        [HandDetection(open_h, "Right", 0.95)],
        [HandDetection(left_pinch_h, "Right", 0.95)],
        [HandDetection(open_h, "Right", 0.95)],
        [HandDetection(left_pinch_h, "Right", 0.95)],
    ]
    cv2 = _FakeCV2(keys=[-1] * (len(detections_seq) - 1) + [ord("q")])
    mouse = _FakeMouse()
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv2)
    monkeypatch.setattr(private_mode, "Camera", _FakeCamera)
    monkeypatch.setattr(private_mode, "HandTracker", lambda **kw: _FakeTracker(detections_seq))
    monkeypatch.setattr(private_mode, "MouseExecutor", lambda: mouse)

    assert private_mode.run_private_session() == 0
    # Only one click (from frame 9), none from frame 7 stale resume pinch
    assert mouse.actions.count(("click", "left")) == 1


def test_private_session_handles_camera_and_mouse_failures(tmp_path, monkeypatch):
    from controller.camera import CameraFailure
    from controller.hand_identity import create_profile, save_profile

    profile_path = tmp_path / "hand_profile.json"
    cal_path = tmp_path / "cal.json"
    monkeypatch.setattr(config, "PRIVATE_PROFILE_PATH", profile_path)
    monkeypatch.setattr(config, "PRIVATE_CALIBRATION_PATH", cal_path)
    open_h = _open_palm_hand()
    left_pinch_h = _open_palm_hand(pinch="left")
    save_profile(create_profile([open_h] * config.MIN_ENROLLMENT_SAMPLES, "Right"), str(profile_path))

    # 1. Failed camera read polls Q and exits 0 cleanly
    cv2_1 = _FakeCV2(keys=[ord("q")])
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv2_1)
    monkeypatch.setattr(private_mode, "Camera", lambda **kw: _FakeCamera(reads=[(False, None)]))
    monkeypatch.setattr(private_mode, "HandTracker", lambda **kw: _FakeTracker([]))
    monkeypatch.setattr(private_mode, "MouseExecutor", lambda: _FakeMouse())
    assert private_mode.run_private_session() == 0
    assert cv2_1.closed

    # 2. CameraFailure exits 1 and cleans up
    cv2_2 = _FakeCV2(keys=[-1])
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv2_2)
    monkeypatch.setattr(
        private_mode,
        "Camera",
        lambda **kw: _FakeCamera(reads=[CameraFailure("camera lost")]),
    )
    assert private_mode.run_private_session() == 1
    assert cv2_2.closed

    # 3. MouseExecutionError exits 1 and cleans up
    cv2_3 = _FakeCV2(keys=[-1] * 10)
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv2_3)
    monkeypatch.setattr(private_mode, "Camera", _FakeCamera)
    monkeypatch.setattr(
        private_mode,
        "HandTracker",
        lambda **kw: _FakeTracker(
            [[HandDetection(open_h, "Right", 0.95)]] * 3
            + [[HandDetection(left_pinch_h, "Right", 0.95)]]
        ),
    )
    monkeypatch.setattr(private_mode, "MouseExecutor", lambda: _FakeMouse(fail_on="click"))
    assert private_mode.run_private_session() == 1
    assert cv2_3.closed
