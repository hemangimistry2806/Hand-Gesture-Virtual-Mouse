"""Fail-closed Private hand gate, local enrollment capture, and mouse control."""

import math
import time
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

from . import config
from .camera import Camera, CameraFailure
from .gesture_engine import LandmarkError, validate_landmarks
from . import hand_identity
from .hand_identity import (
    MATCH_AMBIGUOUS,
    MATCH_CONFIDENT,
    MATCH_INVALID,
    MATCH_NONE,
    MATCH_UNCERTAIN,
    ThresholdPolicy,
    assess_enrollment_sample,
    evaluate_detection_match,
    handedness_eligible,
    is_enrollment_consistent,
    resolve_threshold_policy,
    scaled_guide_box,
    create_profile_from_hand_features,
    profile_handednesses,
)
from .hand_tracker import HandDetection, HandTracker
from .main import GestureController, WINDOW_NAME, _draw_status
from .mouse_executor import MouseExecutionError, MouseExecutor

PRIVATE_RECOVERY_FRAMES = 3
# Starting continuity bound only; must be checked with real camera movement.
CONTINUITY_MAX_PALM_WIDTHS_PER_FRAME = 1.5


class GateStepResult(NamedTuple):
    selected: Optional[HandDetection]
    gate_state: str
    decision: str
    score: Optional[float]
    tracking_confidence: float
    detected_hands: int
    streak: int
    reason: str
    mouse_allowed: bool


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

    Ambiguous multiple hands, uncertain matches, low tracking confidence, or
    broken continuity suspend mouse control immediately and require consecutive
    confident matches before control resumes.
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

    @property
    def streak(self) -> int:
        return self._streak

    def _remember(self, detection: HandDetection) -> None:
        center, width = _hand_center_and_width(detection)
        self._center = center
        self._palm_width = width
        self._side = detection.handedness

    def _continuity_matches(
        self, profile: dict, detection: HandDetection
    ) -> Tuple[bool, Optional[Tuple[float, float]], Optional[float], str]:
        if not handedness_eligible(
            profile, detection.handedness, detection.handedness_score
        ):
            label = detection.handedness
            conf = float(detection.handedness_score)
            if (
                label in ("Left", "Right")
                and math.isfinite(conf)
                and conf >= config.HAND_SIDE_CONFIDENCE_MIN
            ):
                return False, None, None, "Wrong hand side ({})".format(label)
            return False, None, None, "Tracking/side confidence too low"

        if self._side is not None and detection.handedness != self._side:
            return False, None, None, "Hand side changed; re-verifying"

        try:
            center, width = _hand_center_and_width(detection)
        except LandmarkError:
            return False, None, None, "Invalid hand landmarks"

        if width < config.MIN_MATCH_PALM_WIDTH_PX:
            return False, None, None, "Hand too small or distant"

        assert self._center is not None and self._palm_width is not None
        travel = math.hypot(center[0] - self._center[0], center[1] - self._center[1])
        limit = CONTINUITY_MAX_PALM_WIDTHS_PER_FRAME * max(width, self._palm_width)
        scale_ratio = width / self._palm_width
        if travel > limit:
            return False, None, None, "Hand position jumped; re-verifying"
        if (
            scale_ratio < config.CONTINUITY_MIN_SCALE_RATIO
            or scale_ratio > config.CONTINUITY_MAX_SCALE_RATIO
        ):
            return False, None, None, "Hand distance jumped; re-verifying"
        return True, center, width, "Continuity valid"

    @staticmethod
    def _is_ambiguous_candidate(assessment: Any) -> bool:
        if assessment.decision in (MATCH_CONFIDENT, MATCH_UNCERTAIN):
            return True
        return (
            assessment.decision == MATCH_NONE
            and assessment.score is not None
            and assessment.score
            <= assessment.uncertain_threshold + config.PROVISIONAL_MULTI_HAND_MARGIN
        )

    def evaluate(
        self,
        profile: dict,
        detections: Sequence[HandDetection],
        threshold: float,
        uncertain_margin: float = 0.0,
    ) -> GateStepResult:
        """Evaluate all detected hands and return gate state and match details."""
        if not math.isfinite(float(threshold)) or threshold < 0:
            self.reset()
            return GateStepResult(
                None, "SUSPENDED", MATCH_INVALID, None, 0.0, len(detections), 0, "Invalid match threshold", False
            )

        detected_hands = len(detections)
        if detected_hands == 0:
            self.reset()
            return GateStepResult(
                None, "SUSPENDED", MATCH_INVALID, None, 0.0, 0, 0, "Enrolled hand not detected", False
            )

        if self._tracking and self._center is not None and self._palm_width is not None:
            if detected_hands == 1:
                detection = detections[0]
                ok, center, width, reason = self._continuity_matches(profile, detection)
                if ok and center is not None and width is not None:
                    self._center, self._palm_width = center, width
                    self._side = detection.handedness
                    return GateStepResult(
                        detection,
                        "ACTIVE",
                        MATCH_CONFIDENT,
                        None,
                        float(detection.handedness_score),
                        1,
                        0,
                        "Tracking enrolled hand",
                        True,
                    )
                self.reset()
                if reason.startswith("Wrong hand"):
                    return GateStepResult(
                        None, "SUSPENDED", MATCH_NONE, None, float(detection.handedness_score), 1, 0, reason, False
                    )
                if "confidence" in reason.lower():
                    return GateStepResult(
                        None, "SUSPENDED", MATCH_UNCERTAIN, None, float(detection.handedness_score), 1, 0, reason, False
                    )
                # Fall through to full verification if position/scale jumped.
            else:
                assessments = [
                    evaluate_detection_match(
                        profile,
                        detection,
                        threshold,
                        uncertain_margin=uncertain_margin,
                    )
                    for detection in detections
                ]
                ambiguous_indices = [
                    index
                    for index, assessment in enumerate(assessments)
                    if self._is_ambiguous_candidate(assessment)
                ]
                if len(ambiguous_indices) == 1 and assessments[ambiguous_indices[0]].decision == MATCH_CONFIDENT:
                    idx = ambiguous_indices[0]
                    detection = detections[idx]
                    ok, center, width, _ = self._continuity_matches(profile, detection)
                    if ok and center is not None and width is not None:
                        self._center, self._palm_width = center, width
                        self._side = detection.handedness
                        return GateStepResult(
                            detection,
                            "ACTIVE",
                            MATCH_CONFIDENT,
                            assessments[idx].score,
                            assessments[idx].handedness_score,
                            detected_hands,
                            0,
                            "Tracking enrolled hand (ignored unrelated hand)",
                            True,
                        )
                self.reset()
                return GateStepResult(
                    None,
                    "SUSPENDED",
                    MATCH_AMBIGUOUS,
                    assessments[0].score,
                    assessments[0].handedness_score,
                    detected_hands,
                    0,
                    "Multiple hands detected - suspended for verification",
                    False,
                )

        assessments = [
            evaluate_detection_match(
                profile,
                detection,
                threshold,
                uncertain_margin=uncertain_margin,
            )
            for detection in detections
        ]

        if detected_hands > 1:
            ambiguous_candidates = [
                assessment
                for assessment in assessments
                if self._is_ambiguous_candidate(assessment)
            ]
            if len(ambiguous_candidates) > 1:
                self._streak = 0
                best_score = min(
                    (a.score for a in ambiguous_candidates if a.score is not None),
                    default=None,
                )
                best_conf = max(a.handedness_score for a in ambiguous_candidates)
                return GateStepResult(
                    None,
                    "SUSPENDED",
                    MATCH_AMBIGUOUS,
                    best_score,
                    best_conf,
                    detected_hands,
                    0,
                    "Multiple hands detected - cannot uniquely identify enrolled hand",
                    False,
                )

        confident = [
            (detections[index], assessments[index])
            for index in range(detected_hands)
            if assessments[index].decision == MATCH_CONFIDENT
        ]
        if len(confident) == 1:
            detection, assessment = confident[0]
            self._streak += 1
            if self._streak < self.recovery_frames:
                return GateStepResult(
                    None,
                    "VERIFYING",
                    MATCH_CONFIDENT,
                    assessment.score,
                    assessment.handedness_score,
                    detected_hands,
                    self._streak,
                    "Verifying enrolled hand ({}/{})".format(
                        self._streak, self.recovery_frames
                    ),
                    False,
                )
            try:
                self._remember(detection)
            except LandmarkError:
                self.reset()
                return GateStepResult(
                    None,
                    "SUSPENDED",
                    MATCH_INVALID,
                    assessment.score,
                    assessment.handedness_score,
                    detected_hands,
                    0,
                    "Invalid hand landmarks",
                    False,
                )
            self._tracking = True
            self._streak = 0
            return GateStepResult(
                detection,
                "ACTIVE",
                MATCH_CONFIDENT,
                assessment.score,
                assessment.handedness_score,
                detected_hands,
                self.recovery_frames,
                "Enrolled hand verified",
                True,
            )

        self._streak = 0
        priority = {
            MATCH_UNCERTAIN: 0,
            MATCH_NONE: 1,
            MATCH_INVALID: 2,
        }
        primary = min(
            assessments,
            key=lambda a: (
                priority.get(a.decision, 3),
                a.score if a.score is not None else float("inf"),
            ),
        )
        return GateStepResult(
            None,
            "SUSPENDED",
            primary.decision,
            primary.score,
            primary.handedness_score,
            detected_hands,
            0,
            primary.reason,
            False,
        )

    def update(
        self,
        profile: dict,
        detections: Sequence[HandDetection],
        threshold: float,
        uncertain_margin: float = 0.0,
    ) -> Optional[HandDetection]:
        """Return a control hand only when unique verification/recovery passes."""
        return self.evaluate(
            profile, detections, threshold, uncertain_margin=uncertain_margin
        ).selected


def _draw_enrollment_guide(
    cv2_module: Any,
    frame: Any,
    feedback: str,
    sample_counts: dict,
    has_backup: bool,
    accepted: bool,
) -> None:
    if hasattr(cv2_module, "rectangle"):
        shape = getattr(frame, "shape", None)
        if shape is not None and len(shape) >= 2:
            x1, y1, x2, y2 = (int(round(v)) for v in scaled_guide_box(shape))
        else:
            x1, y1, x2, y2 = config.ENROLLMENT_GUIDE_BOX
        box_color = (0, 255, 0) if accepted else (0, 255, 255)
        cv2_module.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

    cv2_module.putText(
        frame,
        "ENROLLMENT ONLY - cursor is inactive",
        (12, 50),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 255, 255),
        2,
    )
    cv2_module.putText(
        frame,
        feedback,
        (12, 74),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 0) if accepted else (0, 215, 255),
        1,
    )
    controls = (
        "S finish both | E restart | C cancel | Q exit"
        if has_backup
        else "S finish both | E restart | Q exit"
    )
    cv2_module.putText(
        frame,
        "L {}  R {} samples | {}".format(
            sample_counts.get("Left", 0), sample_counts.get("Right", 0), controls
        ),
        (12, 456),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.46,
        (0, 255, 255),
        1,
    )


def _draw_private_debug_overlay(
    cv2_module: Any,
    frame: Any,
    step: Optional[GateStepResult],
    policy: Optional[ThresholdPolicy],
    enrolling: bool,
    detected_hands: int,
    fps: float,
    frame_ms: float,
    control: Optional[GestureController],
) -> None:
    if enrolling or step is None:
        lines = (
            "Debug | Gate: ENROLLING | Mouse: SUSPENDED | Hands: {}".format(detected_hands),
            "Filter: Enrollment capture (no mouse actions)",
            "FPS: {:.1f} | frame: {:.2f} ms".format(fps, frame_ms),
        )
    else:
        score_text = "n/a" if step.score is None else "{:.3f}".format(step.score)
        thr_text = (
            "n/a"
            if policy is None
            else "{:.3f} (unc <={:.3f})".format(
                policy.accept_threshold,
                policy.accept_threshold + policy.uncertain_margin,
            )
        )
        policy_tag = (
            "Calibrated"
            if policy is not None and policy.validated
            else "Provisional (unvalidated)"
        )
        lines = (
            "Gate: {} | Mouse: {} | Hands: {} | Streak: {}/{}".format(
                step.gate_state,
                "ACTIVE" if step.mouse_allowed else "SUSPENDED",
                step.detected_hands,
                step.streak,
                PRIVATE_RECOVERY_FRAMES,
            ),
            "Decision: {} | Score: {} | Thr: {}".format(
                step.decision, score_text, thr_text
            ),
            "Track conf: {:.2f} | Filter: {}".format(
                step.tracking_confidence, policy_tag
            ),
            "Reason: {}".format(step.reason),
        )

    for index, line in enumerate(lines):
        cv2_module.putText(
            frame,
            line,
            (8, 96 + index * 19),
            cv2_module.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 0),
            1,
        )

    if control is not None and step is not None and step.mouse_allowed:
        control.draw_debug_overlay(
            frame, fps, frame_ms, start_y=96 + len(lines) * 19
        )


def _format_tracking_status(
    step: GateStepResult,
    policy: ThresholdPolicy,
    now: float,
    enrollment_success_until: float,
) -> Tuple[str, Tuple[int, int, int]]:
    if step.gate_state == "ACTIVE" and step.mouse_allowed:
        tag = "calibrated" if policy.validated else "provisional filter"
        return "Private control active ({})".format(tag), (0, 255, 0)

    if now < enrollment_success_until and step.detected_hands == 0:
        return "Enrollment successful! Show enrolled hand to activate", (0, 255, 0)

    if step.gate_state == "VERIFYING":
        return (
            "Waiting for enrolled hand ({}/{})".format(
                step.streak, PRIVATE_RECOVERY_FRAMES
            ),
            (0, 255, 255),
        )

    if step.decision == MATCH_AMBIGUOUS:
        return "Private control suspended: multiple hands detected", (0, 0, 255)
    if step.decision == MATCH_UNCERTAIN:
        return "Private control suspended: matching uncertain", (0, 165, 255)
    if step.detected_hands == 0:
        return "Waiting for enrolled hand (control suspended)", (0, 215, 255)
    return "Private control suspended: {}".format(step.reason), (0, 0, 255)


def _load_initial_profile() -> Tuple[Optional[dict], str]:
    try:
        profile = hand_identity.load_profile()
        try:
            resolve_threshold_policy(
                profile,
                explicit_threshold=getattr(config, "PRIVATE_MATCH_THRESHOLD", None),
            )
        except ValueError as exc:
            print("Warning: saved hand profile needs re-enrollment: {}".format(exc))
            return None, "Saved profile is too variable - please re-enroll"
        return profile, ""
    except FileNotFoundError:
        return None, "Enrollment required: no saved profile found"
    except (OSError, ValueError) as exc:
        print("Warning: saved hand profile could not be loaded: {}".format(exc))
        return None, "Corrupted profile detected - re-enrollment required"


def _build_enrolled_profile(
    collected_by_side: dict,
    require_both: bool = False,
    existing_profile: Optional[dict] = None,
) -> Tuple[Optional[dict], str, Tuple[str, ...]]:
    ready = {
        side: list(samples)
        for side, samples in collected_by_side.items()
        if side in ("Left", "Right") and len(samples) >= config.MIN_ENROLLMENT_SAMPLES
    }
    if not ready:
        return None, "Need at least {} valid samples from one hand".format(
            config.MIN_ENROLLMENT_SAMPLES
        ), ()
    for side, samples in ready.items():
        consistent, reason = is_enrollment_consistent(samples, side)
        if not consistent:
            return None, "{} hand: {}".format(side, reason), (side,)
    # Re-enrolling from an existing profile adds a previously absent side or
    # replaces only the side just scanned. Keep the other side's template.
    combined = {}
    if existing_profile is not None:
        for side in profile_handednesses(existing_profile):
            combined[side] = (
                existing_profile["features"]
                if side == existing_profile["handedness"]
                else existing_profile["additional_hands"][side]
            )
    combined.update(ready)
    if require_both and set(combined) != {"Left", "Right"}:
        return None, "Enroll both Left and Right hands before saving", ()
    return create_profile_from_hand_features(combined), "", ()


def _enrollment_has_both_sides(
    collected_by_side: dict, existing_profile: Optional[dict] = None
) -> bool:
    """Return true once each side has a template and new samples were collected."""
    ready_sides = {
        side
        for side, samples in collected_by_side.items()
        if side in ("Left", "Right")
        and len(samples) >= config.MIN_ENROLLMENT_SAMPLES
    }
    if not ready_sides:
        return False
    enrolled_sides = set(ready_sides)
    if existing_profile is not None:
        enrolled_sides.update(profile_handednesses(existing_profile))
    return enrolled_sides == {"Left", "Right"}


def _collect_enrollment_frame(
    detections: Sequence[HandDetection],
    frame_shape: Optional[Sequence[int]],
    frame_index: int,
    collected_by_side: dict,
) -> Tuple[str, bool]:
    """Collect valid Left and Right observations independently in one frame."""
    if not detections:
        return "Show open palm(s) in the guide", False

    feedback = []
    seen_sides = set()
    accepted_any = False
    for detection in detections:
        side = detection.handedness
        if side not in ("Left", "Right"):
            feedback.append("Hand side unclear")
            continue
        if side in seen_sides:
            feedback.append("{} label duplicated; separate hands".format(side))
            continue
        seen_sides.add(side)
        valid, reason, features = assess_enrollment_sample(
            detection.landmarks,
            side,
            detection.handedness_score,
            expected_side=None,
            frame_shape=frame_shape,
        )
        if not valid or features is None:
            feedback.append("{}: {}".format(side, reason))
            continue
        accepted_any = True
        feedback.append("{}: ready".format(side))
        if frame_index % config.ENROLLMENT_FRAME_STRIDE == 0:
            collected_by_side[side].append(features)
    return " | ".join(feedback), accepted_any


def _reset_session_control(
    gate: PrivateHandGate,
    control: Optional[GestureController],
    now: float,
) -> None:
    gate.reset()
    if control is not None:
        control.reset_for_suspension(now)


def run_private_session() -> int:
    """Run local Private-mode enrollment, hand matching, and gated mouse control."""
    import cv2

    camera = Camera(cv2_module=cv2)
    tracker = None
    try:
        tracker = HandTracker(cv2_module=cv2, max_num_hands=2)
        profile, notice_text = _load_initial_profile()

        enrolling = profile is None
        backup_profile: Optional[dict] = None
        collected_by_side = {"Left": [], "Right": []}
        frame_index = 0
        explicit_threshold = getattr(config, "PRIVATE_MATCH_THRESHOLD", None)
        controls_enabled = bool(config.PRIVATE_MODE_ENABLED)
        if not controls_enabled:
            notice_text = "Private control disabled: real-user matching validation required"

        mouse = MouseExecutor() if controls_enabled else None
        control = (
            GestureController(
                tracker=None,
                mouse=mouse,
                cv2_module=cv2,
                screen_size=mouse.screen_size(),
            )
            if controls_enabled and mouse is not None
            else None
        )
        threshold_policy: Optional[ThresholdPolicy] = (
            resolve_threshold_policy(profile, explicit_threshold=explicit_threshold)
            if profile is not None
            else None
        )
        gate = PrivateHandGate()
        debug_overlay = False
        was_controlled = False
        previous_frame_at: Optional[float] = None
        last_reopen_at: Optional[float] = None
        frame_gap_started_at: Optional[float] = None
        hand_loss_started_at: Optional[float] = None
        enrollment_success_until = 0.0
        cv2.namedWindow(WINDOW_NAME)

        def save_enrollment(now: float, require_both: bool = False) -> bool:
            nonlocal profile, threshold_policy, backup_profile, enrolling
            nonlocal notice_text, hand_loss_started_at, enrollment_success_until
            new_profile, reason, rejected_sides = _build_enrolled_profile(
                collected_by_side,
                require_both=require_both,
                existing_profile=backup_profile,
            )
            if new_profile is None:
                for side in rejected_sides:
                    collected_by_side[side] = []
                notice_text = reason
                return False
            hand_identity.save_profile(new_profile)
            profile = new_profile
            threshold_policy = resolve_threshold_policy(
                profile, explicit_threshold=explicit_threshold
            )
            backup_profile = None
            enrolling = False
            notice_text = ""
            hand_loss_started_at = None
            enrollment_success_until = now + 3.0
            _reset_session_control(gate, control, now)
            print(
                "Enrollment successful! Saved feature templates for {} hand(s); no images stored.".format(
                    len(profile_handednesses(profile))
                )
            )
            return True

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
                _reset_session_control(gate, control, gap_now)
                was_controlled = False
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
                if now - frame_gap_started_at > config.PRIVATE_MAX_FRAME_AGE_SECONDS:
                    _reset_session_control(gate, control, now)
                    was_controlled = False
                frame_gap_started_at = None
            if previous_frame_at is not None:
                if now - previous_frame_at > config.PRIVATE_MAX_FRAME_AGE_SECONDS:
                    _reset_session_control(gate, control, now)
                    was_controlled = False
            frame_elapsed = 0.0 if previous_frame_at is None else now - previous_frame_at
            fps = 1.0 / frame_elapsed if frame_elapsed > 0 else 0.0

            preview, detections = tracker.process_detections_with_frame(frame)
            frame_index += 1
            step: Optional[GateStepResult] = None

            if enrolling:
                was_controlled = False
                gate.reset()
                if control is not None:
                    control.reset_for_suspension(now)
                feedback = notice_text or "Show both hands, or enroll them one at a time"
                feedback, accepted_now = _collect_enrollment_frame(
                    detections,
                    getattr(preview, "shape", None),
                    frame_index,
                    collected_by_side,
                )
                if notice_text and not detections:
                    feedback = notice_text
                if accepted_now:
                    notice_text = ""
                _draw_enrollment_guide(
                    cv2,
                    preview,
                    feedback,
                    {side: len(samples) for side, samples in collected_by_side.items()},
                    backup_profile is not None,
                    accepted_now,
                )
                if _enrollment_has_both_sides(collected_by_side, backup_profile):
                    save_enrollment(now, require_both=True)
            else:
                if profile is not None and controls_enabled and threshold_policy is not None:
                    step = gate.evaluate(
                        profile,
                        detections,
                        threshold_policy.accept_threshold,
                        uncertain_margin=threshold_policy.uncertain_margin,
                    )
                    allowed = step.mouse_allowed
                    if allowed:
                        hand_loss_started_at = None
                    elif hand_loss_started_at is None:
                        hand_loss_started_at = now

                    if control is not None:
                        if was_controlled and not allowed:
                            control.reset_for_suspension(now)
                        elif not allowed and (
                            now - hand_loss_started_at >= config.PRIVATE_HAND_LOSS_LOCK_SECONDS
                        ):
                            control.reset_for_suspension(now)
                        if allowed and not was_controlled and step.selected is not None:
                            control.sync_pinch_on_resume(step.selected.landmarks)

                        _, fist_exit = control.process_hand(
                            preview,
                            step.selected.landmarks if allowed and step.selected is not None else None,
                            now,
                        )
                        if fist_exit:
                            return 0
                    was_controlled = allowed
                    state_text, state_color = _format_tracking_status(
                        step, threshold_policy, now, enrollment_success_until
                    )
                    banner_text = (
                        "Filter: Calibrated (FAR {:.1%} FRR {:.1%}) - not biometric auth".format(
                            threshold_policy.validation_far or 0.0,
                            threshold_policy.validation_frr or 0.0,
                        )
                        if threshold_policy.validated
                        else "Filter: Provisional (unvalidated - not biometric auth)"
                    )
                    cv2.putText(
                        preview,
                        banner_text,
                        (12, 48),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 255, 255),
                        1,
                    )
                else:
                    if not controls_enabled:
                        state_text = "Private control disabled: real-user matching validation required"
                        state_color = (0, 0, 255)
                    else:
                        state_text = "Enrollment required: press E to enroll"
                        state_color = (0, 215, 255)

                cv2.putText(
                    preview,
                    state_text,
                    (12, 456),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    state_color,
                    1,
                )
                hint_text = (
                    "Enrolled {} hand(s) | E add/re-enroll | D delete | X debug | Q exit".format(
                        len(profile_handednesses(profile))
                    )
                    if profile is not None
                    else "No profile | E enroll | X debug | Q exit"
                )
                cv2.putText(
                    preview,
                    hint_text,
                    (12, 434),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                )

            if debug_overlay:
                frame_ms = (time.perf_counter() - frame_started_at) * 1000.0
                _draw_private_debug_overlay(
                    cv2,
                    preview,
                    step,
                    threshold_policy,
                    enrolling,
                    len(detections),
                    fps,
                    frame_ms,
                    control,
                )

            previous_frame_at = now
            _draw_status(cv2, preview, "Private", fps)
            cv2.imshow(WINDOW_NAME, preview)
            key = cv2.waitKey(1) & 0xFF
            if ord("A") <= key <= ord("Z"):
                key += ord("a") - ord("A")
            if key in (ord("q"), 27):
                return 0
            if key == ord("s") and enrolling:
                save_enrollment(now, require_both=True)
            if key == ord("e"):
                if not enrolling and profile is not None:
                    backup_profile = profile
                enrolling = True
                collected_by_side = {"Left": [], "Right": []}
                frame_index = 0
                notice_text = ""
                hand_loss_started_at = None
                was_controlled = False
                _reset_session_control(gate, control, now)
            elif key == ord("c") and enrolling and backup_profile is not None:
                profile = backup_profile
                backup_profile = None
                enrolling = False
                collected_by_side = {"Left": [], "Right": []}
                notice_text = ""
                hand_loss_started_at = None
                threshold_policy = resolve_threshold_policy(
                    profile, explicit_threshold=explicit_threshold
                )
                _reset_session_control(gate, control, now)
            elif key == ord("d") and profile is not None:
                hand_identity.delete_profile()
                profile = None
                backup_profile = None
                threshold_policy = None
                enrolling = True
                collected_by_side = {"Left": [], "Right": []}
                frame_index = 0
                notice_text = "Profile deleted - enrollment required"
                hand_loss_started_at = None
                was_controlled = False
                _reset_session_control(gate, control, now)
            elif key == ord("x"):
                debug_overlay = not debug_overlay
                if control is not None:
                    control.debug_overlay = debug_overlay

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
