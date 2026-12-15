"""Two-mode launcher; importing this module opens no camera or GUI resources."""

import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

from . import config
from .gesture_engine import (
    ClickEdgeDetector,
    FistHoldTimer,
    LandmarkError,
    control_point,
    finger_fold_states,
    is_fist,
    map_to_screen,
    thumb_is_folded,
    validate_landmarks,
)
from .cursor_smoothing import CursorSmoother

FIST_EXIT_SECONDS = 2.0
WINDOW_NAME = "SecureSight"


class GestureController:
    """Shared original-style gesture and cursor pipeline for selected hands."""

    def __init__(
        self,
        tracker: Any,
        mouse: Any,
        cv2_module: Any,
        screen_size: Tuple[int, int],
    ) -> None:
        self.tracker = tracker
        self.mouse = mouse
        self.cv2 = cv2_module
        self.screen_width, self.screen_height = screen_size
        self.smoothing = self._new_smoother()
        self.fist_timer = FistHoldTimer()
        self.click_edges = ClickEdgeDetector()
        self.debug_overlay = False
        self._debug_snapshot: Optional[Tuple[str, ...]] = None

    @staticmethod
    def _new_smoother() -> CursorSmoother:
        return CursorSmoother(
            smoothing=config.PUBLIC_CURSOR_SMOOTHING,
            jitter_threshold=config.PUBLIC_CURSOR_JITTER_THRESHOLD,
            sample_window=config.PUBLIC_CURSOR_MEDIAN_WINDOW,
        )

    def reset_smoothing(self) -> None:
        self.smoothing = self._new_smoother()

    def _reset_absent_hand(self, now: float) -> None:
        self.fist_timer.update(False, False, now)
        self.click_edges.reset()

    def reset_for_suspension(self, now: float) -> None:
        """Clear all gesture, pinch, fist, and smoothing state on control suspension."""
        self.reset_smoothing()
        self._reset_absent_hand(now)
        self._debug_snapshot = None

    def sync_pinch_on_resume(self, landmarks: Sequence[Sequence[float]]) -> None:
        """Seed pinch state on resume so a held pinch cannot trigger a stale click."""
        try:
            points = validate_landmarks(landmarks)
        except LandmarkError:
            self.click_edges.reset()
            return
        thumb = points[4]
        left_distance = math.hypot(points[8][0] - thumb[0], points[8][1] - thumb[1])
        right_distance = math.hypot(points[12][0] - thumb[0], points[12][1] - thumb[1])
        palm_width = math.hypot(
            points[5][0] - points[17][0], points[5][1] - points[17][1]
        )
        self.click_edges.seed_without_click(
            left_distance, right_distance, palm_width=palm_width
        )

    def process_frame(self, frame: Any, now: float) -> Tuple[Any, bool]:
        """Return preview and whether the two-second fist exit was reached."""
        preview, hands = self.tracker.process_with_frame(frame)
        return self.process_hand(preview, hands[0] if hands else None, now)

    def process_hand(
        self, preview: Any, landmarks: Optional[Sequence[Sequence[float]]], now: float
    ) -> Tuple[Any, bool]:
        """Process exactly one selected hand, or suspend on ``None``."""
        self._debug_snapshot = None
        if landmarks is None:
            self._reset_absent_hand(now)
            return preview, False

        try:
            points = validate_landmarks(landmarks)
            cursor_point = control_point(landmarks)
            fist = is_fist(landmarks)
        except LandmarkError:
            self._reset_absent_hand(now)
            return preview, False

        for _, (x, y) in points.items():
            self.cv2.circle(preview, (x, y), 3, (0, 255, 0), -1)

        if hasattr(self.cv2, "rectangle"):
            self.cv2.rectangle(
                preview,
                (config.PRIVATE_CONTROL_MARGIN, config.PRIVATE_CONTROL_MARGIN),
                (
                    config.CAMERA_WIDTH - config.PRIVATE_CONTROL_MARGIN,
                    config.CAMERA_HEIGHT - config.PRIVATE_CONTROL_MARGIN,
                ),
                (255, 0, 255),
                2,
            )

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
            max(0, self.screen_width - 1),
            max(0, self.screen_height - 1),
            frame_margin=config.PRIVATE_CONTROL_MARGIN,
        )
        emitted = self.smoothing.update(mapped_x, mapped_y)
        if emitted is not None:
            # Mapping and smoothing remain floating point until this boundary.
            self.mouse.move(*emitted)

        thumb = points[4]
        left_distance = math.hypot(points[8][0] - thumb[0], points[8][1] - thumb[1])
        right_distance = math.hypot(points[12][0] - thumb[0], points[12][1] - thumb[1])
        palm_width = math.hypot(
            points[5][0] - points[17][0], points[5][1] - points[17][1]
        )
        left_click, right_click = self.click_edges.update(
            left_distance, right_distance, palm_width=palm_width
        )
        if self.debug_overlay:
            self._set_debug_snapshot(points, fist, left_distance, right_distance)
        if palm_width > 0:
            pinch_limit = palm_width * config.CLICK_PINCH_ACTIVATION_PALM_RATIO
            if left_distance < pinch_limit:
                self.cv2.circle(preview, tuple(int(v) for v in points[8]), 12, (0, 255, 0), -1)
            if right_distance < pinch_limit:
                self.cv2.circle(preview, tuple(int(v) for v in points[12]), 12, (0, 0, 255), -1)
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
            "Palm: {:.1f}px | pinch <{:.2f}x palm | release >{:.2f}x palm".format(
                palm_width,
                config.CLICK_PINCH_ACTIVATION_PALM_RATIO,
                config.CLICK_PINCH_RELEASE_PALM_RATIO,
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

    def draw_debug_overlay(
        self, frame: Any, fps: float, frame_ms: float, start_y: int = 50
    ) -> None:
        if not self.debug_overlay or self._debug_snapshot is None:
            return
        lines = self._debug_snapshot + (
            "FPS: {:.1f} | frame: {:.2f} ms".format(fps, frame_ms),
        )
        for index, line in enumerate(lines):
            self.cv2.putText(
                frame,
                line,
                (8, start_y + index * 20),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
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


def choose_mode(input_fn=None, output_fn=print) -> str:
    """Prompt for the only two product modes or application exit."""
    reader = input if input_fn is None else input_fn
    while True:
        output_fn("SecureSight: 1 = Public   2 = Private   q = Exit")
        choice = reader("Choose mode: ").strip().lower()
        if choice in ("1", "public"):
            return "public"
        if choice in ("2", "private"):
            return "private"
        if choice in ("q", "quit", "exit"):
            return "quit"
        output_fn("Choose Public, Private, or Exit.")


def launch_original_mouse(root: Optional[Path] = None, runner=None) -> int:
    """Launch the unchanged baseline script in a separate Python process."""
    repository_root = root or Path(__file__).resolve().parents[1]
    run = subprocess.call if runner is None else runner
    return int(
        run([sys.executable, str(repository_root / "Mouse.py")], cwd=str(repository_root))
    )


def main(input_fn=None, output_fn=print, public_runner=None, private_runner=None) -> int:
    """Run the two-mode launcher without opening hardware during import."""
    mode = choose_mode(input_fn=input_fn, output_fn=output_fn)
    if mode == "quit":
        return 0
    if mode == "public":
        return launch_original_mouse(runner=public_runner)
    if private_runner is None:
        from .private_mode import run_private_session
        private_runner = run_private_session
    return int(private_runner())


if __name__ == "__main__":
    raise SystemExit(main())
