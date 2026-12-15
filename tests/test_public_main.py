"""Hardware-free tests for mode launching and the shared mouse controller."""

import subprocess
import sys
from pathlib import Path

import pytest

from controller import config
from controller.main import GestureController, choose_mode, launch_original_mouse, main
from controller.mouse_executor import MouseExecutionError, MouseExecutor


def hand():
    return [[landmark_id, 100 + landmark_id * 5, 120 + landmark_id * 3]
            for landmark_id in range(21)]


def shifted_hand(shift):
    return [[landmark_id, x + shift, y] for landmark_id, x, y in hand()]


def fist_hand():
    points = {item[0]: item[1:] for item in hand()}
    points[5], points[17], points[4] = (100, 100), (160, 100), (105, 100)
    for mcp_id in (5, 9, 13, 17):
        points[mcp_id] = (100 + (mcp_id - 5) * 12, 100)
        points[mcp_id + 1] = (points[mcp_id][0], 110)
        points[mcp_id + 2] = (points[mcp_id][0] + 10, 110)
        points[mcp_id + 3] = (points[mcp_id][0] + 10, 115)
    return [[landmark_id, *points[landmark_id]] for landmark_id in range(21)]


class FakeCV2:
    FONT_HERSHEY_SIMPLEX = 0

    def __init__(self):
        self.text = []

    def putText(self, frame, text, *args):
        self.text.append(text)
        return frame

    def circle(self, *args):
        return None


class FakeTracker:
    def __init__(self, hands):
        self.hands = list(hands)

    def process_with_frame(self, frame):
        return frame, self.hands.pop(0)


class FakeMouse:
    def __init__(self, fail=False):
        self.actions = []
        self.fail = fail

    def move(self, x, y):
        self.actions.append(("move", x, y))
        if self.fail:
            raise MouseExecutionError("move failed")

    def click(self, button):
        self.actions.append(("click", button))


def test_mode_prompt_selects_only_public_private_or_quit_and_retries_invalid():
    outputs = []
    answers = iter(("invalid", "2"))
    assert choose_mode(lambda prompt: next(answers), outputs.append) == "private"
    assert any("Choose Public" in output for output in outputs)
    assert any("1 = Public   2 = Private" in output for output in outputs)
    assert choose_mode(lambda prompt: "q", lambda message: None) == "quit"


def test_public_launch_runs_original_mouse_script_in_repo_root(tmp_path):
    calls = []
    def runner(args, cwd):
        calls.append((args, cwd))
        return 7
    assert launch_original_mouse(tmp_path, runner) == 7
    args, cwd = calls[0]
    assert args[0]  # current Python executable
    assert args[1] == str(tmp_path / "Mouse.py")
    assert cwd == str(tmp_path)


def test_main_routes_public_private_and_quit_without_importing_hardware():
    public_calls, private_calls = [], []
    assert main(lambda prompt: "1", lambda message: None,
                public_runner=lambda args, cwd: public_calls.append((args, cwd)) or 0) == 0
    assert len(public_calls) == 1
    assert public_calls[0][0][1].endswith("Mouse.py")
    assert main(lambda prompt: "2", lambda message: None,
                private_runner=lambda: private_calls.append(True) or 0) == 0
    assert private_calls == [True]
    assert main(lambda prompt: "q", lambda message: None) == 0


def test_launcher_and_private_logic_import_without_hardware_packages():
    script = r"""
import builtins
blocked = {"cv2", "mediapipe", "pyautogui"}
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split(".", 1)[0] in blocked:
        raise AssertionError("eager optional dependency import: " + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import controller.main
import controller.private_mode
import controller.hand_identity
import tools.capture_hand_validation
import tools.evaluate_hand_matching
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_shared_gesture_controller_resets_on_absence_and_malformed_hand():
    cv2, mouse = FakeCV2(), FakeMouse()
    controller = GestureController(FakeTracker([[], [[]]]), mouse, cv2, (1920, 1080))
    controller.fist_timer.update(True, True, 10.0)
    controller.click_edges.update(20.0, 100.0)
    controller.process_frame(object(), 11.0)
    assert controller.fist_timer.started_at is None
    _, should_exit = controller.process_frame(object(), 12.0)
    assert not should_exit
    assert controller.fist_timer.started_at is None
    assert mouse.actions == []


def test_shared_gesture_controller_moves_and_clicks_selected_hand():
    cv2, mouse = FakeCV2(), FakeMouse()
    controller = GestureController(
        FakeTracker([[hand()], [shifted_hand(100)]]), mouse, cv2, (1920, 1080)
    )
    controller.process_frame(object(), 1.0)
    assert ("click", "left") in mouse.actions
    controller.process_frame(object(), 2.0)
    assert any(action[0] == "move" for action in mouse.actions)


def test_cursor_mapping_uses_last_valid_desktop_pixel(monkeypatch):
    import controller.main as main_module

    mapped_inputs = []

    def map_for_screen(x, y, width, height, frame_margin=None):
        mapped_inputs.append((x, y, width, height, frame_margin))
        return float(width), float(height)

    monkeypatch.setattr(main_module, "map_to_screen", map_for_screen)
    controller = GestureController(None, FakeMouse(), FakeCV2(), (1920, 1080))
    controller.process_hand(object(), hand(), 1.0)
    index_x, index_y = hand()[8][1:]
    assert mapped_inputs == [
        (index_x, index_y, 1919, 1079, config.PRIVATE_CONTROL_MARGIN)
    ]


def test_private_selected_hand_api_suspends_without_mouse_actions():
    cv2, mouse = FakeCV2(), FakeMouse()
    controller = GestureController(None, mouse, cv2, (1920, 1080))
    controller.process_hand(object(), None, 1.0)
    assert mouse.actions == []


def test_two_second_fist_exits_from_shared_controller():
    cv2, mouse = FakeCV2(), FakeMouse()
    controller = GestureController(
        FakeTracker([[fist_hand()], [fist_hand()]]), mouse, cv2, (1920, 1080)
    )
    assert controller.process_frame(object(), 10.0)[1] is False
    assert controller.process_frame(object(), 12.0)[1] is True
    assert mouse.actions == []


def test_mouse_executor_disables_further_calls_after_execution_error():
    class Backend:
        FAILSAFE = True
        PAUSE = 99.0

        def __init__(self):
            self.calls = []

        def moveTo(self, x, y):
            self.calls.append(("move", x, y))
            raise OSError("device failure")

        def click(self, **kwargs):
            self.calls.append(("click", kwargs))

        def size(self):
            return (1920, 1080)

    backend = Backend()
    executor = MouseExecutor(backend)
    assert backend.FAILSAFE is False
    assert backend.PAUSE == 0.0
    with pytest.raises(MouseExecutionError):
        executor.move(1, 2)
    with pytest.raises(MouseExecutionError):
        executor.click("left")
    assert backend.calls == [("move", 1, 2)]


def test_mode_prompt_accepts_exit_and_public_private_names():
    assert choose_mode(lambda prompt: "exit", lambda message: None) == "quit"
    assert choose_mode(lambda prompt: "PUBLIC", lambda message: None) == "public"
    assert choose_mode(lambda prompt: "PRIVATE", lambda message: None) == "private"


def test_shared_controller_reset_and_sync_pinch_on_resume_prevent_stale_clicks():
    cv2, mouse = FakeCV2(), FakeMouse()
    controller = GestureController(None, mouse, cv2, (1920, 1080))
    controller.fist_timer.update(True, True, 1.0)
    controller.smoothing.update(500.0, 400.0)
    controller.reset_for_suspension(2.0)
    assert controller.fist_timer.started_at is None
    assert controller.smoothing.previous is None

    # hand() has thumb-index distance well under pinch activation threshold
    controller.sync_pinch_on_resume(hand())
    controller.process_hand(object(), hand(), 3.0)
    assert ("click", "left") not in mouse.actions


def test_shared_controller_supports_right_click_when_middle_pinched():
    cv2, mouse = FakeCV2(), FakeMouse()
    right_pinch = hand()
    # Move index tip (8) far from thumb (4), and move middle tip (12) onto thumb (4)
    right_pinch[8] = [8, right_pinch[4][1] + 90, right_pinch[4][2] + 90]
    right_pinch[12] = [12, right_pinch[4][1] + 2, right_pinch[4][2] + 2]
    controller = GestureController(None, mouse, cv2, (1920, 1080))
    controller.process_hand(object(), right_pinch, 1.0)
    assert ("click", "right") in mouse.actions
