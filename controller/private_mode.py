"""Fail-closed Private hand gate and local enrollment capture workflow."""

import math
import time
from typing import Any, List, Optional, Sequence, Tuple

from . import config
from .camera import Camera, CameraFailure
from .gesture_engine import FistHoldTimer, LandmarkError, validate_landmarks
from .hand_identity import (
    create_profile_from_features,
    extract_features,
    handedness_eligible,
    match_score,
    save_profile,
)
from .hand_tracker import HandDetection, HandTracker
from .main import GestureController, WINDOW_NAME, _draw_status
from .mouse_executor import MouseExecutionError, MouseExecutor

PRIVATE_RECOVERY_FRAMES = 3
# Starting continuity bound only; must be checked with real camera movement.
CONTINUITY_MAX_PALM_WIDTHS_PER_FRAME = 1.5


def _hand_center_and_width(detection: HandDetection) -> Tuple[Tuple[float, float], float]:
    points = validate_landmarks(detection.landmarks)
    center = points[0]
    width = math.hypot(
        points[5][0] - points[17][0], points[5][1] - points[17][1]
    )
    if width < config.MIN_PALM_WIDTH_PX:
        raise LandmarkError("palm too small for continuity tracking")
    return center, width


class PrivateHandGate:
    """Verify on entry/reacquisition, then follow the unique nearby hand.

    Candidate matching remains disabled in the application until measured
    validation selects a threshold. Continuity uses handedness and wrist
    proximity; ambiguous or broken continuity suspends control.
    """

    def __init__(self, recovery_frames: int = PRIVATE_RECOVERY_FRAMES) -> None:
        self.recovery_frames = recovery_frames
        self._tracking = False
        self._center: Optional[Tuple[float, float]] = None
        self._palm_width: Optional[float] = None
        self._side: Optional[str] = None
        self._streak = 0

    def reset(self) -> None:
        self._tracking = False
        self._center = None
        self._palm_width = None
        self._side = None
        self._streak = 0

    @property
    def tracking(self) -> bool:
        return self._tracking

    def _remember(self, detection: HandDetection) -> None:
        center, width = _hand_center_and_width(detection)
        self._center = center
        self._palm_width = width
        self._side = detection.handedness

    def _verified_candidates(
        self,
        profile: dict,
        detections: Sequence[HandDetection],
        threshold: float,
    ) -> List[HandDetection]:
        matches = []
        for detection in detections:
            if not handedness_eligible(
                profile, detection.handedness, detection.handedness_score
            ):
                continue
            try:
                if match_score(profile, detection.landmarks) <= threshold:
                    matches.append(detection)
            except (LandmarkError, ValueError):
                continue
        return matches

    def update(
        self,
        profile: dict,
        detections: Sequence[HandDetection],
        threshold: float,
    ) -> Optional[HandDetection]:
        """Return a control hand only when unique verification/recovery passes."""
        if not math.isfinite(float(threshold)) or threshold < 0:
            self.reset()
            return None

        if self._tracking and self._center is not None and self._palm_width is not None:
            nearby = []
            for detection in detections:
                if not handedness_eligible(
                    profile, detection.handedness, detection.handedness_score
                ):
                    continue
                try:
                    center, width = _hand_center_and_width(detection)
                except LandmarkError:
                    continue
                travel = math.hypot(center[0] - self._center[0], center[1] - self._center[1])
                limit = CONTINUITY_MAX_PALM_WIDTHS_PER_FRAME * max(width, self._palm_width)
                if travel <= limit:
                    nearby.append((detection, center, width))
            if len(nearby) == 1:
                detection, center, width = nearby[0]
                self._center, self._palm_width = center, width
                self._side = detection.handedness
                return detection
            self._tracking = False
            self._streak = 0
            self._center = None
            self._palm_width = None
            self._side = None

        matches = self._verified_candidates(profile, detections, threshold)
        if len(matches) != 1:
            self._streak = 0
            return None
        self._streak += 1
        if self._streak < self.recovery_frames:
            return None
        detection = matches[0]
        try:
            self._remember(detection)
        except LandmarkError:
            self.reset()
            return None
        self._tracking = True
        self._streak = 0
        return detection


def _draw_enrollment_guide(cv2_module: Any, frame: Any) -> None:
    cv2_module.rectangle(frame, (190, 70), (450, 420), (0, 255, 255), 2)
    cv2_module.putText(
        frame,
        "ENROLLMENT ONLY - cursor is not active yet",
        (12, 45),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
    )
    cv2_module.putText(
        frame,
        "Open hand in box; slowly rotate and change distance",
        (12, 68),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        1,
    )


def run_private_session() -> int:
    """Enroll feature-only profile; mouse control stays disabled without review."""
    import cv2

    camera = Camera(cv2_module=cv2)
    tracker = None
    try:
        tracker = HandTracker(cv2_module=cv2, max_num_hands=2)
        try:
            from .hand_identity import load_profile
            profile = load_profile()
        except (OSError, ValueError):
            profile = None

        enrolling = profile is None
        collected = []
        enrolled_side: Optional[str] = None
        frame_index = 0
        threshold = getattr(config, "PRIVATE_MATCH_THRESHOLD", None)
        controls_enabled = bool(
            config.PRIVATE_MODE_ENABLED
            and isinstance(threshold, (int, float))
            and math.isfinite(float(threshold))
            and threshold >= 0
        )
        mouse = MouseExecutor() if controls_enabled else None
        control = (
            GestureController(
                tracker=None,
                mouse=mouse,
                cv2_module=cv2,
                screen_size=mouse.screen_size(),
            )
            if controls_enabled
            else None
        )
        gate = PrivateHandGate()
        was_controlled = False
        previous_frame_at: Optional[float] = None
        last_reopen_at: Optional[float] = None
        frame_gap_started_at: Optional[float] = None
        hand_loss_started_at: Optional[float] = None
        locked = False
        cv2.namedWindow(WINDOW_NAME)

        while True:
            frame_started_at = time.perf_counter()
            try:
                success, frame = camera.read()
            except CameraFailure as exc:
                print("Private camera error: {}".format(exc))
                return 1
            if not success or frame is None:
                gap_now = time.monotonic()
                if frame_gap_started_at is None:
                    frame_gap_started_at = gap_now
                gate.reset()
                was_controlled = False
                if control is not None:
                    control.reset_smoothing()
                if gap_now - frame_gap_started_at >= config.PRIVATE_FRAME_GAP_LOCK_SECONDS:
                    locked = True
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return 0
                now = time.monotonic()
                if last_reopen_at is None or now - last_reopen_at >= 1.0:
                    last_reopen_at = now
                    try:
                        camera.reopen()
                    except CameraFailure as exc:
                        print("Private camera error: {}".format(exc))
                        return 1
                continue
            last_reopen_at = None

            now = time.monotonic()
            if frame_gap_started_at is not None:
                gap_duration = now - frame_gap_started_at
                if gap_duration >= config.PRIVATE_FRAME_GAP_LOCK_SECONDS:
                    locked = True
                elif gap_duration > config.PRIVATE_MAX_FRAME_AGE_SECONDS:
                    gate.reset()
                    was_controlled = False
                    if control is not None:
                        control.reset_smoothing()
                frame_gap_started_at = None
            if previous_frame_at is not None:
                frame_age = now - previous_frame_at
                if frame_age > config.PRIVATE_FRAME_GAP_LOCK_SECONDS:
                    locked = True
                elif frame_age > config.PRIVATE_MAX_FRAME_AGE_SECONDS:
                    gate.reset()
                    was_controlled = False
                    if control is not None:
                        control.reset_smoothing()
            frame_elapsed = 0.0 if previous_frame_at is None else now - previous_frame_at
            fps = 1.0 / frame_elapsed if frame_elapsed > 0 else 0.0

            preview, detections = tracker.process_detections_with_frame(frame)
            frame_index += 1
            if locked:
                state_text = "LOCKED: restart SecureSight to try again"
            elif enrolling:
                _draw_enrollment_guide(cv2, preview)
                cv2.putText(
                    preview,
                    "Enrollment: {} / {} samples | Q cancel".format(
                        len(collected), config.MIN_ENROLLMENT_SAMPLES
                    ),
                    (12, 455),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1,
                )
                if frame_index % 3 == 0 and len(detections) == 1:
                    detection = detections[0]
                    if (
                        detection.handedness in ("Left", "Right")
                        and detection.handedness_score >= config.HAND_SIDE_CONFIDENCE_MIN
                    ):
                        try:
                            feature_vector = extract_features(detection.landmarks)
                        except LandmarkError:
                            feature_vector = None
                        if feature_vector is not None:
                            if enrolled_side is None:
                                enrolled_side = detection.handedness
                            if detection.handedness == enrolled_side:
                                collected.append(feature_vector)
                if len(collected) >= config.MIN_ENROLLMENT_SAMPLES:
                    profile = create_profile_from_features(collected, enrolled_side)
                    save_profile(profile)
                    enrolling = False
                    gate.reset()
                    print("Saved hand feature profile. No images were retained.")
            else:
                if profile is not None and controls_enabled:
                    selected = gate.update(profile, detections, float(threshold))
                    allowed = selected is not None
                    if allowed:
                        hand_loss_started_at = None
                    elif hand_loss_started_at is None:
                        hand_loss_started_at = now
                    elif now - hand_loss_started_at >= config.PRIVATE_HAND_LOSS_LOCK_SECONDS:
                        locked = True
                    if control is not None:
                        if was_controlled and not allowed:
                            control.reset_smoothing()
                        _, fist_exit = control.process_hand(
                            preview,
                            selected.landmarks if selected is not None else None,
                            now,
                        )
                        if fist_exit:
                            return 0
                        control.draw_debug_overlay(
                            preview,
                            fps,
                            (time.perf_counter() - frame_started_at) * 1000.0,
                        )
                    was_controlled = allowed
                    state_text = (
                        "Private hand matched" if allowed
                        else "LOCKED: hand unavailable" if locked
                        else "Control suspended: matching uncertain"
                    )
                else:
                    state_text = (
                        "Private control disabled: real-user matching validation required"
                    )
                    if profile is None:
                        state_text = "No profile. Press E to enroll."
                cv2.putText(
                    preview,
                    state_text,
                    (12, 455),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (0, 0, 255) if not controls_enabled else (0, 255, 0),
                    1,
                )
                if profile is not None:
                    cv2.putText(
                        preview,
                        "Profile local | E re-enroll | D delete | X debug | Q exit",
                        (12, 432),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1,
                    )

            previous_frame_at = now
            _draw_status(cv2, preview, "Private", fps)
            cv2.imshow(WINDOW_NAME, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return 0
            if key == ord("e") and profile is not None:
                enrolling = True
                collected = []
                enrolled_side = None
                frame_index = 0
                was_controlled = False
                gate.reset()
                if control is not None:
                    control.reset_smoothing()
                    control.click_edges.reset()
                    control.fist_timer = FistHoldTimer()
            elif key == ord("d") and profile is not None:
                from .hand_identity import delete_profile
                delete_profile()
                profile = None
                enrolling = True
                collected = []
                enrolled_side = None
                gate.reset()
                if control is not None:
                    control.reset_smoothing()
                    control.click_edges.reset()
                    control.fist_timer = FistHoldTimer()
            elif key == ord("x") and control is not None:
                control.debug_overlay = not control.debug_overlay

    except MouseExecutionError as exc:
        print("Private mouse execution error: {}".format(exc))
        return 1
    finally:
        try:
            if tracker is not None:
                tracker.close()
        finally:
            camera.release()
            cv2.destroyAllWindows()
