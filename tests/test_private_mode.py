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


def test_continuity_tracks_unique_nearby_hand_without_reverifying_each_frame(monkeypatch):
    gate, profile, candidate = PrivateHandGate(), make_profile(), detected()
    for _ in range(3):
        gate.update(profile, [candidate], 0.001)
    assert gate.tracking

    def unexpected_reverification(*args, **kwargs):
        raise AssertionError("stable continuity should not re-run template matching")

    monkeypatch.setattr("controller.private_mode.match_score", unexpected_reverification)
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


def test_private_mode_is_disabled_without_empirical_validation():
    assert config.PRIVATE_MODE_ENABLED is False
    assert config.PRIVATE_MATCH_THRESHOLD is None


def test_private_session_never_constructs_mouse_executor_while_disabled(monkeypatch):
    resources = {}
    class FakeCV2:
        FONT_HERSHEY_SIMPLEX = 0

        def __init__(self):
            self.text = []
            self.closed = False

        def putText(self, frame, text, *args):
            self.text.append(text)
            return frame

        def imshow(self, *args):
            return None

        def namedWindow(self, *args):
            return None

        def waitKey(self, delay):
            return ord("q")

        def destroyAllWindows(self):
            self.closed = True

    class FakeCamera:
        released = False

        def __init__(self, **kwargs):
            resources["camera"] = self

        def read(self):
            return True, object()

        def release(self):
            self.released = True

    class FakeTracker:
        closed = False

        def __init__(self, **kwargs):
            resources["tracker"] = self

        def process_detections_with_frame(self, frame):
            return frame, [detected()]

        def close(self):
            self.closed = True

    cv2 = FakeCV2()
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv2)
    monkeypatch.setattr(private_mode, "Camera", FakeCamera)
    monkeypatch.setattr(private_mode, "HandTracker", FakeTracker)
    monkeypatch.setattr(
        "controller.hand_identity.load_profile",
        lambda: make_profile(),
    )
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
