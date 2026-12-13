"""Runnable Public-mode controller; importing this module opens no resources."""

import math
import time
from typing import Any, Callable, Optional, Sequence, Tuple

from . import config
from .camera import Camera, CameraFailure
from .gesture_engine import (
    ClickEdgeDetector,
    FistHoldTimer,
    LandmarkError,
    SmoothingState,
    control_point,
    is_fist,
    map_to_screen,
    finger_fold_states,
    thumb_is_folded,
    validate_landmarks,
)
from .hand_tracker import HandTracker
from .mouse_executor import MouseExecutionError, MouseExecutor

FIST_EXIT_SECONDS = 2.0
REOPEN_INTERVAL_SECONDS = 1.0
WINDOW_NAME = "SecureSight"
START_PROMPT = "1 = Public   2 = Private (not available yet)   q = quit"


class PublicMode:
    """Frame-level Public behavior, separated for hardware-free testing."""

    def __init__(
        self,
        tracker: Any,
        mouse: Any,
        cv2_module: Any,
        screen_size: Tuple[int, int],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tracker = tracker
        self.mouse = mouse
        self.cv2 = cv2_module
        self.screen_width, self.screen_height = screen_size
        self.clock = clock
        self.smoothing = SmoothingState()
        self.fist_timer = FistHoldTimer()
        self.click_edges = ClickEdgeDetector()
        self.debug_overlay = False
        self._debug_snapshot: Optional[Tuple[str, ...]] = None

    def _reset_absent_hand(self, now: float) -> None:
        self.fist_timer.update(False, False, now)
        self.click_edges.reset()

    def process_frame(self, frame: Any, now: float) -> Tuple[Any, bool]:
        """Return preview and whether the two-second fist exit was reached."""
        self._debug_snapshot = None
        preview, hands = self.tracker.process_with_frame(frame)
        if not hands:
            self._reset_absent_hand(now)
            return preview, False

        landmarks = hands[0]
        try:
            points = validate_landmarks(landmarks)
            cursor_point = control_point(landmarks)
            fist = is_fist(landmarks)
        except LandmarkError:
            self._reset_absent_hand(now)
            return preview, False

        for _, (x, y) in points.items():
            self.cv2.circle(preview, (x, y), 3, (0, 255, 0), -1)

        elapsed = self.fist_timer.update(True, fist, now)
        if fist:
            if self.debug_overlay:
                self._set_debug_snapshot(points, fist, None, None)
            remaining = max(0.0, FIST_EXIT_SECONDS - (elapsed or 0.0))
            self.cv2.putText(
                preview,
                "Hold Fist to Quit: {:.1f}s".format(remaining),
                (50, config.CAMERA_HEIGHT - 60),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
            return preview, (elapsed is not None and elapsed >= FIST_EXIT_SECONDS)

        mapped_x, mapped_y = map_to_screen(
            cursor_point[0],
            cursor_point[1],
            self.screen_width,
            self.screen_height,
        )
        emitted = self.smoothing.update(mapped_x, mapped_y)
        if emitted is not None:
            # SmoothingState emits integer cursor coordinates; mapping and its
            # smoothing history remain floating point until this boundary.
            self.mouse.move(*emitted)

        thumb = points[4]
        left_distance = math.hypot(points[8][0] - thumb[0], points[8][1] - thumb[1])
        right_distance = math.hypot(points[12][0] - thumb[0], points[12][1] - thumb[1])
        left_click, right_click = self.click_edges.update(left_distance, right_distance)
        if self.debug_overlay:
            self._set_debug_snapshot(points, fist, left_distance, right_distance)
        if left_click:
            self.mouse.click("left")
        elif right_click:
            self.mouse.click("right")

        self.cv2.circle(preview, cursor_point, 8, (255, 0, 255), -1)
        return preview, False

    def _set_debug_snapshot(
        self,
        points: Any,
        fist: bool,
        left_distance: Optional[float],
        right_distance: Optional[float],
    ) -> None:
        thumb = points[4]
        if left_distance is None:
            left_distance = math.hypot(points[8][0] - thumb[0], points[8][1] - thumb[1])
        if right_distance is None:
            right_distance = math.hypot(points[12][0] - thumb[0], points[12][1] - thumb[1])
        palm_width = math.hypot(
            points[5][0] - points[17][0], points[5][1] - points[17][1]
        )
        if palm_width > 0:
            left_ratio = left_distance / palm_width
            right_ratio = right_distance / palm_width
        else:
            left_ratio = right_ratio = None

        finger_flags = finger_fold_states(tuple(
            [landmark_id, x, y] for landmark_id, (x, y) in points.items()
        ))
        thumb_folded = thumb_is_folded(tuple(
            [landmark_id, x, y] for landmark_id, (x, y) in points.items()
        ))
        left_state = self._click_edge_state("left")
        right_state = self._click_edge_state("right")
        left_ratio_text = "n/a" if left_ratio is None else "{:.2f}".format(left_ratio)
        right_ratio_text = "n/a" if right_ratio is None else "{:.2f}".format(right_ratio)
        self._debug_snapshot = (
            "Debug | thumb-index: {:.1f}px ({}) | thumb-middle: {:.1f}px ({})".format(
                left_distance,
                left_ratio_text if left_ratio is None else left_ratio_text + "x palm",
                right_distance,
                right_ratio_text if right_ratio is None else right_ratio_text + "x palm",
            ),
            "Palm width: {:.1f}px | click <{}px | release >{}px".format(
                palm_width,
                config.CLICK_THRESHOLD,
                config.CLICK_RELEASE_THRESHOLD,
            ),
            "Fist: {} | thumb folded: {} | fingers i:{} m:{} r:{} p:{}".format(
                fist,
                thumb_folded,
                finger_flags["index"],
                finger_flags["middle"],
                finger_flags["ring"],
                finger_flags["pinky"],
            ),
            "Click edges: L {} | R {}".format(left_state, right_state),
        )

    def _click_edge_state(self, button: str) -> str:
        if self.click_edges._active[button]:
            return "active"
        if self.click_edges._armed[button]:
            return "armed"
        return "suppressed"

    def draw_debug_overlay(self, frame: Any, fps: float, frame_ms: float) -> None:
        if not self.debug_overlay or self._debug_snapshot is None:
            return
        lines = self._debug_snapshot + (
            "FPS: {:.1f} | frame: {:.2f} ms".format(fps, frame_ms),
        )
        for index, line in enumerate(lines):
            self.cv2.putText(
                frame,
                line,
                (8, 50 + index * 22),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (0, 255, 255),
                1,
            )


def _draw_status(cv2_module: Any, frame: Any, mode: str, fps: float) -> None:
    cv2_module.putText(
        frame,
        "Mode: {} | FPS: {:.1f}".format(mode, fps),
        (12, 28),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 0, 0),
        2,
    )


def run_application(
    camera: Any,
    tracker: Any,
    mouse: Any,
    cv2_module: Any,
    clock: Callable[[], float] = time.monotonic,
    stderr: Any = None,
    frame_clock: Callable[[], float] = time.perf_counter,
) -> int:
    """Run selection and Public mode using supplied adapters."""
    import sys

    error_stream = stderr if stderr is not None else sys.stderr
    last_reopen_at: Optional[float] = None
    previous_frame_at: Optional[float] = None
    public: Optional[PublicMode] = None

    try:
        while True:
            frame_started_at = frame_clock()
            try:
                success, frame = camera.read()
            except CameraFailure as exc:
                print("Camera error: {}".format(exc), file=error_stream)
                return 1

            now = clock()
            if not success or frame is None:
                # waitKey is called on every failed read so q/Esc remains usable.
                key = cv2_module.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return 0
                if last_reopen_at is None or now - last_reopen_at >= REOPEN_INTERVAL_SECONDS:
                    last_reopen_at = now
                    try:
                        camera.reopen()
                    except CameraFailure as exc:
                        print("Camera error: {}".format(exc), file=error_stream)
                        return 1
                continue

            last_reopen_at = None
            if public is None:
                cv2_module.putText(
                    frame,
                    START_PROMPT,
                    (12, 28),
                    cv2_module.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )
                cv2_module.imshow(WINDOW_NAME, frame)
                key = cv2_module.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return 0
                if key == ord("1"):
                    public = PublicMode(
                        tracker,
                        mouse,
                        cv2_module,
                        mouse.screen_size(),
                        clock,
                    )
                # Key 2 intentionally has no Private implementation yet.
                continue

            elapsed = 0.0 if previous_frame_at is None else now - previous_frame_at
            previous_frame_at = now
            fps = 1.0 / elapsed if elapsed > 0 else 0.0
            preview, fist_exit = public.process_frame(frame, now)
            frame_ms = (frame_clock() - frame_started_at) * 1000.0
            public.draw_debug_overlay(preview, fps, frame_ms)
            _draw_status(cv2_module, preview, "Public", fps)
            cv2_module.imshow(WINDOW_NAME, preview)
            if fist_exit:
                return 0
            key = cv2_module.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return 0
            if key == ord("d"):
                public.debug_overlay = not public.debug_overlay
    except MouseExecutionError as exc:
        print("Mouse execution error: {}".format(exc), file=error_stream)
        return 1
    finally:
        try:
            tracker.close()
        finally:
            try:
                camera.release()
            finally:
                cv2_module.destroyAllWindows()


def main() -> int:
    """Construct hardware adapters and run the application."""
    import cv2

    camera = Camera(cv2_module=cv2)
    tracker = None
    try:
        tracker = HandTracker(cv2_module=cv2)
        mouse = MouseExecutor()
    except Exception:
        try:
            if tracker is not None:
                tracker.close()
        finally:
            try:
                camera.release()
            finally:
                cv2.destroyAllWindows()
        raise
    return run_application(camera, tracker, mouse, cv2)


if __name__ == "__main__":
    raise SystemExit(main())
