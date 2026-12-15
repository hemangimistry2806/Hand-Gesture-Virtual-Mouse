"""Deterministic, hardware-independent gesture and cursor calculations.

Landmarks use the baseline ``[[id, x, y], ...]`` format and represent one hand
only. Callers must never combine landmarks from multiple hands.
"""

import math
from types import MappingProxyType
from typing import Dict, Optional, Sequence, Tuple

from . import config

Point = Tuple[float, float]
Landmarks = Sequence[Sequence[float]]
FingerStates = Dict[str, bool]


class LandmarkError(ValueError):
    """Raised when one hand's 21 landmark points are malformed or degenerate."""


_FINGERS = MappingProxyType({
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
})


def validate_landmarks(landmarks: Landmarks) -> Dict[int, Point]:
    """Validate and index exactly one complete set of unique 0..20 landmarks."""
    if landmarks is None:
        raise LandmarkError("landmarks cannot be None")
    try:
        if len(landmarks) != 21:
            raise LandmarkError("exactly 21 landmarks are required")
    except TypeError as exc:
        raise LandmarkError("landmarks must be a sized sequence") from exc

    points: Dict[int, Point] = {}
    for item in landmarks:
        try:
            if len(item) != 3:
                raise LandmarkError("each landmark must contain exactly id, x, and y")
            raw_id, raw_x, raw_y = item
            landmark_id = int(raw_id)
            if isinstance(raw_id, bool) or landmark_id != raw_id:
                raise LandmarkError("landmark ids must be integers from 0 through 20")
            if landmark_id < 0 or landmark_id > 20:
                raise LandmarkError("landmark ids must be integers from 0 through 20")
            if landmark_id in points:
                raise LandmarkError("duplicate landmark id: {}".format(landmark_id))
            x, y = float(raw_x), float(raw_y)
            if not math.isfinite(x) or not math.isfinite(y):
                raise LandmarkError("landmark coordinates must be finite")
            points[landmark_id] = (raw_x, raw_y)
        except LandmarkError:
            raise
        except (TypeError, ValueError, OverflowError) as exc:
            raise LandmarkError("malformed landmark entry") from exc

    if set(points) != set(range(21)):
        raise LandmarkError("landmark ids must contain every id from 0 through 20")
    return points


def control_point(landmarks: Landmarks) -> Tuple[int, int]:
    """Return the baseline integer-division midpoint of tips 8 and 12."""
    points = validate_landmarks(landmarks)
    index_tip = points[8]
    middle_tip = points[12]
    return (
        (index_tip[0] + middle_tip[0]) // 2,
        (index_tip[1] + middle_tip[1]) // 2,
    )


def _interp_clamped(value: float, low: float, high: float, output_high: float) -> float:
    if value <= low:
        return 0.0
    if value >= high:
        return float(output_high)
    # Match np.interp's slope-first evaluation order. Algebraically equivalent
    # expressions can differ by an ulp before the baseline int() truncation.
    slope = output_high / (high - low)
    return slope * (value - low)


def map_to_screen(
    control_x: float,
    control_y: float,
    screen_width: int,
    screen_height: int,
    frame_margin: Optional[int] = None,
) -> Tuple[float, float]:
    """Map camera coordinates to the screen, clamped like ``np.interp``.

    ``frame_margin`` defaults to the original baseline margin. Private mode may
    pass a wider control region without changing the frozen baseline mapping.
    """
    margin = config.FRAME_MARGIN if frame_margin is None else int(frame_margin)
    x = _interp_clamped(
        control_x,
        margin,
        config.CAMERA_WIDTH - margin,
        screen_width,
    )
    y = _interp_clamped(
        control_y,
        margin,
        config.CAMERA_HEIGHT - margin,
        screen_height,
    )
    return x, y


class SmoothingState:
    """Baseline 1/7 smoothing and 5 px jitter filter, with B9 initialization.

    The first valid position is emitted directly and seeds the floating-point
    smoothing state. Callers should skip ``update`` on missing-hand frames;
    this class deliberately does not reset or reseed for hand loss.
    """

    def __init__(self) -> None:
        self._previous: Optional[Point] = None

    @property
    def previous(self) -> Optional[Point]:
        return self._previous

    def update(self, target_x: float, target_y: float) -> Optional[Tuple[int, int]]:
        target = (float(target_x), float(target_y))
        if self._previous is None:
            self._previous = target
            return int(target[0]), int(target[1])

        previous_x, previous_y = self._previous
        distance = math.hypot(target[0] - previous_x, target[1] - previous_y)
        if distance <= config.JITTER_THRESHOLD:
            return None

        current_x = previous_x + (target[0] - previous_x) / config.SMOOTHING
        current_y = previous_y + (target[1] - previous_y) / config.SMOOTHING
        self._previous = (current_x, current_y)
        return int(current_x), int(current_y)


def _distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _joint_angle_degrees(a: Point, vertex: Point, c: Point) -> Optional[float]:
    """Interior angle at vertex; a straight finger is approximately 180°."""
    ax, ay = a[0] - vertex[0], a[1] - vertex[1]
    cx, cy = c[0] - vertex[0], c[1] - vertex[1]
    denominator = math.hypot(ax, ay) * math.hypot(cx, cy)
    if denominator == 0:
        return None
    cosine = (ax * cx + ay * cy) / denominator
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def _thumb_is_folded(points: Dict[int, Point]) -> bool:
    """Candidate thumb rule: tip-to-index-MCP distance relative to palm width.

    Assumes an extended thumb lies farther from index MCP (5) than a tucked
    thumb, with palm width (5 to 17) providing scale normalization. This simple
    relation may fail for unusual thumb poses, occlusion, or hand orientations
    in 2D projection; it is a fixture-evaluation candidate, not ground truth.
    """
    palm_width = _distance(points[5], points[17])
    if palm_width < config.MIN_PALM_WIDTH_PX:
        raise LandmarkError(
            "palm width {:.6g}px is below the {:.6g}px minimum".format(
                palm_width, config.MIN_PALM_WIDTH_PX
            )
        )
    return _distance(points[4], points[5]) / palm_width < config.THUMB_FOLD_PALM_WIDTH_RATIO


def thumb_is_folded(landmarks: Landmarks) -> bool:
    """Apply the provisional scale-normalized B1 thumb-fold candidate."""
    return _thumb_is_folded(validate_landmarks(landmarks))


def finger_fold_states(
    landmarks: Landmarks,
    candidate: Optional[str] = None,
) -> FingerStates:
    """Evaluate four fingers with one selectable B2 candidate.

    ``joint_angle`` compares MCP-PIP-DIP interior angle. ``relative_distance``
    compares fingertip-to-MCP distance normalized by MCP-to-PIP distance.
    Both are rotation- and scale-tolerant in ideal 2D landmarks, but may behave
    differently under perspective, occlusion, partial flexion, and noisy points.
    Neither candidate has been selected or validated.
    """
    selected = candidate or config.FOLD_DETECTION_CANDIDATE
    if selected not in config.FOLD_DETECTION_CANDIDATES:
        raise ValueError("unknown fold-detection candidate: {}".format(selected))

    points = validate_landmarks(landmarks)
    return _finger_fold_states_from_points(points, selected)


def _finger_fold_states_from_points(
    points: Dict[int, Point], selected: str
) -> FingerStates:
    states: FingerStates = {}

    for name, (mcp_id, pip_id, dip_id, tip_id) in _FINGERS.items():
        if selected == "joint_angle":
            angle = _joint_angle_degrees(points[mcp_id], points[pip_id], points[dip_id])
            states[name] = (
                angle is not None
                and angle < config.JOINT_ANGLE_FOLD_THRESHOLD_DEGREES
            )
        else:
            proximal_length = _distance(points[mcp_id], points[pip_id])
            if proximal_length == 0:
                states[name] = False
            else:
                normalized_tip_distance = (
                    _distance(points[mcp_id], points[tip_id]) / proximal_length
                )
                states[name] = normalized_tip_distance < config.RELATIVE_DISTANCE_FOLD_RATIO

    return states


def is_fist(landmarks: Landmarks, candidate: Optional[str] = None) -> bool:
    """Return true when all four fingers and the candidate thumb rule are folded."""
    points = validate_landmarks(landmarks)
    selected = candidate or config.FOLD_DETECTION_CANDIDATE
    if selected not in config.FOLD_DETECTION_CANDIDATES:
        raise ValueError("unknown fold-detection candidate: {}".format(selected))
    return _thumb_is_folded(points) and all(
        _finger_fold_states_from_points(points, selected).values()
    )


class FistHoldTimer:
    """Deterministic B3 hold timer; callers supply timestamps and hand presence."""

    def __init__(self) -> None:
        self._started_at: Optional[float] = None
        self._last_update_at: Optional[float] = None

    @property
    def started_at(self) -> Optional[float]:
        return self._started_at

    def update(
        self,
        hand_present: bool,
        fist_detected: bool,
        now: float,
    ) -> Optional[float]:
        if self._last_update_at is not None and now < self._last_update_at:
            raise ValueError("now must be non-decreasing")
        self._last_update_at = now

        if not hand_present or not fist_detected:
            self._started_at = None
            return None
        if self._started_at is None:
            self._started_at = now
        return now - self._started_at


class ClickEdgeDetector:
    """Independent pinch edges with baseline left priority and suppression."""

    def __init__(self) -> None:
        self._active = {"left": False, "right": False}
        self._armed = {"left": True, "right": True}

    def reset(self) -> None:
        """Clear click-edge state when the tracked hand disappears."""
        self._active = {"left": False, "right": False}
        self._armed = {"left": True, "right": True}

    @staticmethod
    def _thresholds(palm_width: Optional[float] = None) -> Tuple[float, float]:
        activation_threshold = config.CLICK_THRESHOLD
        release_threshold = config.CLICK_RELEASE_THRESHOLD
        if palm_width is not None and math.isfinite(float(palm_width)) and palm_width > 0:
            activation_threshold = palm_width * config.CLICK_PINCH_ACTIVATION_PALM_RATIO
            release_threshold = palm_width * config.CLICK_PINCH_RELEASE_PALM_RATIO
        return activation_threshold, release_threshold

    def seed_without_click(
        self,
        left_distance: float,
        right_distance: float,
        palm_width: Optional[float] = None,
    ) -> None:
        """Synchronize active pinch state on resume without emitting a click."""
        activation_threshold, _ = self._thresholds(palm_width)
        for button, distance in (("left", left_distance), ("right", right_distance)):
            if distance < activation_threshold:
                self._active[button] = True
                self._armed[button] = False
            else:
                self._active[button] = False
                self._armed[button] = True

    def update(
        self,
        left_distance: float,
        right_distance: float,
        palm_width: Optional[float] = None,
    ) -> Tuple[bool, bool]:
        """Return ``(left_click, right_click)`` events for this frame only."""
        activation_threshold, release_threshold = self._thresholds(palm_width)

        distances = {"left": left_distance, "right": right_distance}
        newly_pressed = {"left": False, "right": False}

        for button, distance in distances.items():
            if distance > release_threshold:
                self._active[button] = False
                self._armed[button] = True
            elif distance < activation_threshold:
                if not self._active[button]:
                    newly_pressed[button] = self._armed[button]
                    self._active[button] = True
                    self._armed[button] = False

        left_has_priority = self._active["left"]
        left_click = newly_pressed["left"]
        right_click = newly_pressed["right"] and not left_has_priority

        if newly_pressed["right"] and left_has_priority:
            # Suppressed right pinch must independently release before retrying.
            self._armed["right"] = False

        return left_click, right_click
