"""Mocked Public-mode tests; no webcam, GUI, or real mouse is used."""

from types import SimpleNamespace

import pytest

from controller.camera import CameraFailure
from controller.gesture_engine import LandmarkError
from controller.main import PublicMode, START_PROMPT, run_application
from controller.mouse_executor import MouseExecutionError, MouseExecutor


def hand():
    """Return a valid synthetic open-ish hand in baseline landmark format."""
    return [[landmark_id, 100 + landmark_id * 5, 120 + landmark_id * 3]
            for landmark_id in range(21)]


def fist_hand():
    points = {item[0]: item[1:] for item in hand()}
    points[5] = (100, 100)
    points[17] = (160, 100)
    points[4] = (105, 100)
    for mcp_id in (5, 9, 13, 17):
        points[mcp_id] = (100 + (mcp_id - 5) * 12, 100)
        points[mcp_id + 1] = (points[mcp_id][0], 110)
        points[mcp_id + 2] = (points[mcp_id][0] + 10, 110)
        points[mcp_id + 3] = (points[mcp_id][0] + 10, 115)
    return [[landmark_id, *points[landmark_id]] for landmark_id in range(21)]


class FakeClock:
    def __init__(self, values):
        self.values = iter(values)

    def __call__(self):
        return next(self.values)


class FakeCV2:
    FONT_HERSHEY_SIMPLEX = 0

    def __init__(self, keys=()):
        self.keys = list(keys)
        self.drawn_text = []
        self.displayed_text = []
        self.frames = []
        self.closed = False

    def putText(self, frame, text, *args):
        self.drawn_text.append(text)
        return frame

    def circle(self, *args):
        return None

    def imshow(self, name, frame):
        self.frames.append((name, frame))
        self.displayed_text.append(list(self.drawn_text))

    def waitKey(self, delay):
        return self.keys.pop(0) if self.keys else -1

    def destroyAllWindows(self):
        self.closed = True


class FakeTracker:
    def __init__(self, outputs=()):
        self.outputs = list(outputs)
        self.closed = False

    def process_with_frame(self, frame):
        hands = self.outputs.pop(0) if self.outputs else []
        if isinstance(hands, Exception):
            raise hands
        return frame, hands

    def close(self):
        self.closed = True


class FakeMouse:
    def __init__(self, fail_on=None):
        self.actions = []
        self.fail_on = fail_on

    def screen_size(self):
        return (1920, 1080)

    def move(self, x, y):
        self.actions.append(("move", x, y))
        if self.fail_on == "move":
            raise MouseExecutionError("move failed")

    def click(self, button):
        self.actions.append(("click", button))
        if self.fail_on == "click":
            raise MouseExecutionError("click failed")


class FakeCamera:
    def __init__(self, reads):
        self.reads = list(reads)
        self.reopens = 0
        self.released = False

    def read(self):
        result = self.reads.pop(0) if self.reads else (True, object())
        if isinstance(result, Exception):
            raise result
        return result

    def reopen(self):
        self.reopens += 1
        return False

    def release(self):
        self.released = True


def test_no_hand_resets_fist_timer_and_click_state_without_mouse_action():
    tracker = FakeTracker([[], [hand()]])
    mouse = FakeMouse()
    mode = PublicMode(tracker, mouse, FakeCV2(), (1920, 1080))
    mode.fist_timer.update(True, True, 10.0)
    mode.click_edges.update(20.0, 100.0)

    mode.process_frame(object(), 11.0)
    assert mode.fist_timer.started_at is None
    mode.process_frame(object(), 12.0)
    assert mouse.actions
    assert mouse.actions[0][0] == "move"
    assert mouse.actions[1] == ("click", "left")


def test_landmark_error_is_treated_as_absence_and_has_no_mouse_action():
    mouse = FakeMouse()
    mode = PublicMode(FakeTracker([[[]]]), mouse, FakeCV2(), (1920, 1080))
    mode.fist_timer.update(True, True, 1.0)
    mode.click_edges.update(20.0, 100.0)
    preview, should_exit = mode.process_frame(object(), 2.0)
    assert preview is not None and not should_exit
    assert mode.fist_timer.started_at is None
    assert mouse.actions == []


def test_camera_failure_polls_quit_key_and_cleans_up_with_nonzero_status():
    camera = FakeCamera([(False, None), CameraFailure("five seconds")])
    tracker, mouse = FakeTracker(), FakeMouse()
    cv2 = FakeCV2(keys=[-1])
    assert run_application(camera, tracker, mouse, cv2, clock=lambda: 2.0) == 1
    assert camera.reopens == 1
    assert camera.released and tracker.closed and cv2.closed


def test_quit_key_is_polled_during_failed_camera_read():
    camera = FakeCamera([(False, None)])
    tracker, mouse = FakeTracker(), FakeMouse()
    cv2 = FakeCV2(keys=[ord("q")])
    assert run_application(camera, tracker, mouse, cv2) == 0
    assert camera.reopens == 0
    assert camera.released and tracker.closed and cv2.closed


@pytest.mark.parametrize("key", [ord("q"), 27])
def test_startup_quit_keys_cleanup(key):
    camera, tracker, mouse = FakeCamera([(True, object())]), FakeTracker(), FakeMouse()
    cv2 = FakeCV2(keys=[key])
    assert run_application(camera, tracker, mouse, cv2) == 0
    assert camera.released and tracker.closed and cv2.closed


def test_mode_selection_prompt_and_private_unavailable_key():
    camera = FakeCamera([(True, object()), (True, object())])
    tracker, mouse = FakeTracker(), FakeMouse()
    cv2 = FakeCV2(keys=[ord("2"), ord("q")])
    assert run_application(camera, tracker, mouse, cv2) == 0
    assert START_PROMPT in cv2.drawn_text
    assert mouse.actions == []
    assert camera.released and tracker.closed and cv2.closed


def test_public_selection_enters_public_loop_and_cleans_up():
    camera = FakeCamera([(True, object()), (True, object())])
    tracker, mouse = FakeTracker([[hand()]]), FakeMouse()
    cv2 = FakeCV2(keys=[ord("1"), ord("q")])
    assert run_application(camera, tracker, mouse, cv2) == 0
    assert mouse.actions and mouse.actions[0][0] == "move"
    assert any("Mode: Public" in text for text in cv2.drawn_text)
    assert camera.released and tracker.closed and cv2.closed


def test_debug_overlay_toggles_with_d_and_reports_tracked_hand_metrics():
    camera = FakeCamera(
        [(True, object()), (True, object()), (True, object()), (True, object())]
    )
    tracker, mouse = FakeTracker([[hand()], [hand()], [hand()]]), FakeMouse()
    cv2 = FakeCV2(keys=[ord("1"), ord("d"), ord("q")])
    frame_clock = FakeClock([0.0, 1.0, 1.025, 2.0, 2.025])
    assert run_application(
        camera,
        tracker,
        mouse,
        cv2,
        clock=lambda: 1.0,
        frame_clock=frame_clock,
    ) == 0
    assert not any("Debug" in text for text in cv2.displayed_text[1])
    assert any("Debug" in text for text in cv2.displayed_text[2])
    assert "Debug" in " ".join(cv2.drawn_text)
    assert any("thumb-index:" in text and "thumb-middle:" in text for text in cv2.drawn_text)
    assert any(
        "Palm width:" in text and "click <40px | release >50px" in text
        for text in cv2.drawn_text
    )
    assert any("Fist:" in text and "fingers i:" in text for text in cv2.drawn_text)
    assert any("Click edges: L active | R armed" in text for text in cv2.drawn_text)
    assert any("FPS:" in text and "25.00 ms" in text for text in cv2.drawn_text)
    assert camera.released and tracker.closed and cv2.closed


def test_two_second_fist_exits_normally_and_cleans_up():
    camera = FakeCamera([(True, object()), (True, object()), (True, object())])
    tracker = FakeTracker([[fist_hand()], [fist_hand()]])
    mouse = FakeMouse()
    cv2 = FakeCV2(keys=[ord("1"), -1])
    clock = FakeClock([1.0, 10.0, 12.0])
    assert run_application(camera, tracker, mouse, cv2, clock=clock) == 0
    assert mouse.actions == []
    assert camera.released and tracker.closed and cv2.closed


def test_mouse_execution_error_stops_run_and_cleans_up():
    camera = FakeCamera([(True, object()), (True, object()), (True, object())])
    tracker, mouse = FakeTracker([[hand()], [hand()]]), FakeMouse(fail_on="move")
    cv2 = FakeCV2(keys=[ord("1"), -1])
    assert run_application(camera, tracker, mouse, cv2) == 1
    assert len(mouse.actions) == 1
    assert camera.released and tracker.closed and cv2.closed


def test_executor_disables_actions_after_first_error():
    class BrokenPyAutoGUI:
        FAILSAFE = True
        PAUSE = 9.9

        def __init__(self):
            self.actions = []

        def moveTo(self, x, y):
            self.actions.append(("move", x, y))
            raise OSError("device error")

        def click(self, **kwargs):
            self.actions.append(("click", kwargs))

        def size(self):
            return (10, 10)

    backend = BrokenPyAutoGUI()
    executor = MouseExecutor(pyautogui_module=backend)
    assert backend.FAILSAFE is False
    assert backend.PAUSE == 0.1
    with pytest.raises(MouseExecutionError):
        executor.move(1, 2)
    with pytest.raises(MouseExecutionError):
        executor.click("left")
    assert backend.actions == [("move", 1, 2)]
