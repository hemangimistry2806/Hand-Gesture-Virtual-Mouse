"""Mock-only MediaPipe/OpenCV tracker tests; no webcam or display is used."""

from types import SimpleNamespace
import subprocess
import sys
from pathlib import Path

from controller.hand_tracker import HandTracker


class FakeHands:
    def __init__(self, results):
        self.results = results
        self.frames = []
        self.closed = False

    def process(self, frame):
        self.frames.append(frame)
        return self.results

    def close(self):
        self.closed = True


class FakeCV2:
    COLOR_BGR2RGB = 17

    def __init__(self):
        self.operations = []
        self.mirrored = SimpleNamespace(shape=(100, 200, 3), marker="mirrored")
        self.rgb = SimpleNamespace(marker="rgb")

    def flip(self, frame, mode):
        self.operations.append(("flip", frame, mode))
        return self.mirrored

    def cvtColor(self, frame, mode):
        self.operations.append(("cvtColor", frame, mode))
        return self.rgb


def fake_hand(offset=0.0):
    landmarks = [
        SimpleNamespace(x=(landmark_id + offset) / 100.0, y=(landmark_id + 1) / 100.0)
        for landmark_id in range(21)
    ]
    return SimpleNamespace(landmark=landmarks)


def fake_mediapipe(results):
    constructed = {}

    def hands_factory(**kwargs):
        constructed["kwargs"] = kwargs
        constructed["instance"] = FakeHands(results)
        return constructed["instance"]

    mp = SimpleNamespace(
        solutions=SimpleNamespace(
            hands=SimpleNamespace(Hands=hands_factory),
        )
    )
    return mp, constructed


def test_tracker_mirrors_before_processing_and_returns_baseline_pixel_format():
    results = SimpleNamespace(multi_hand_landmarks=[fake_hand()])
    mp, constructed = fake_mediapipe(results)
    cv2 = FakeCV2()
    tracker = HandTracker(mediapipe_module=mp, cv2_module=cv2)
    source = SimpleNamespace(shape=(100, 200, 3), marker="source")

    mirrored, hands = tracker.process_with_frame(source)

    assert mirrored is cv2.mirrored
    assert cv2.operations[0] == ("flip", source, 1)
    assert cv2.operations[1] == ("cvtColor", cv2.mirrored, cv2.COLOR_BGR2RGB)
    assert constructed["instance"].frames == [cv2.rgb]
    assert constructed["kwargs"] == {
        "max_num_hands": 1,
        "min_detection_confidence": 0.7,
        "min_tracking_confidence": 0.7,
    }
    assert len(hands) == 1
    assert len(hands[0]) == 21
    assert hands[0][0] == [0, 0, 1]
    assert hands[0][20] == [20, 40, 21]
    tracker.close()
    assert constructed["instance"].closed is True


def test_tracker_keeps_each_hand_in_a_separate_landmark_collection():
    results = SimpleNamespace(multi_hand_landmarks=[fake_hand(), fake_hand(10)])
    mp, _ = fake_mediapipe(results)
    tracker = HandTracker(mediapipe_module=mp, cv2_module=FakeCV2())

    hands = tracker.process(SimpleNamespace(shape=(100, 200, 3)))

    assert len(hands) == 2
    assert len(hands[0]) == len(hands[1]) == 21
    assert hands[0][5] == [5, 10, 6]
    assert hands[1][5] == [5, 30, 6]


def test_tracker_returns_empty_list_when_no_hand_is_detected():
    mp, _ = fake_mediapipe(SimpleNamespace(multi_hand_landmarks=None))
    tracker = HandTracker(mediapipe_module=mp, cv2_module=FakeCV2())
    assert tracker.process(SimpleNamespace(shape=(100, 200, 3))) == []


def test_tracker_returns_per_hand_handedness_for_private_filtering():
    handedness = [
        SimpleNamespace(classification=[SimpleNamespace(label="Right", score=0.91)]),
        SimpleNamespace(classification=[SimpleNamespace(label="Left", score=0.88)]),
    ]
    results = SimpleNamespace(
        multi_hand_landmarks=[fake_hand(), fake_hand(10)],
        multi_handedness=handedness,
    )
    mp, constructed = fake_mediapipe(results)
    tracker = HandTracker(
        mediapipe_module=mp,
        cv2_module=FakeCV2(),
        max_num_hands=2,
    )
    _, detections = tracker.process_detections_with_frame(
        SimpleNamespace(shape=(100, 200, 3))
    )
    assert constructed["kwargs"]["max_num_hands"] == 2
    assert len(detections) == 2
    assert detections[0].landmarks[5] == [5, 10, 6]
    assert detections[0].handedness == "Right"
    assert detections[0].handedness_score == 0.91
    assert detections[1].handedness == "Left"


def test_adapter_modules_import_without_opencv_or_mediapipe():
    script = r"""
import builtins
blocked = {"cv2", "mediapipe"}
original_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split(".", 1)[0] in blocked:
        raise AssertionError("forbidden eager import: " + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded
import controller.camera
import controller.hand_tracker
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
