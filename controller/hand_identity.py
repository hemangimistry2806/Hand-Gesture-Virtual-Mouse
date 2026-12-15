"""Experimental hand-geometry profiles; not biometric identity proof.

Features are scale-normalized 2D landmark lengths. Camera frames and images are
never written to a profile. Real-user genuine/impostor evaluation is required
before a threshold may authorize Private-mode mouse actions.
"""

import json
import math
import os
import tempfile
from statistics import median
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

from . import config
from .gesture_engine import (
    LandmarkError,
    finger_fold_states,
    is_fist,
    validate_landmarks,
)

FEATURE_VERSION = 1
CALIBRATION_VERSION = 1
FEATURE_NAMES = (
    "palm_length_ratio",
    "thumb_1_ratio", "thumb_2_ratio", "thumb_3_ratio",
    "index_1_ratio", "index_2_ratio", "index_3_ratio",
    "middle_1_ratio", "middle_2_ratio", "middle_3_ratio",
    "ring_1_ratio", "ring_2_ratio", "ring_3_ratio",
    "pinky_1_ratio", "pinky_2_ratio", "pinky_3_ratio",
    "palm_spread_1_ratio", "palm_spread_2_ratio", "palm_spread_3_ratio",
    "wrist_index_ratio", "wrist_middle_ratio", "wrist_ring_ratio",
    "wrist_pinky_ratio",
)
FEATURE_COUNT = len(FEATURE_NAMES)
Landmarks = Sequence[Sequence[float]]
FeatureVector = Tuple[float, ...]
Profile = Dict[str, Any]

MATCH_CONFIDENT = "confident_match"
MATCH_UNCERTAIN = "uncertain"
MATCH_NONE = "no_match"
MATCH_AMBIGUOUS = "ambiguous"
MATCH_INVALID = "invalid"


class ObservationAssessment(NamedTuple):
    valid: bool
    palm_width: float
    palm_aspect: float
    reason: str
    features: Optional[FeatureVector]


class MatchAssessment(NamedTuple):
    decision: str
    score: Optional[float]
    threshold: float
    uncertain_threshold: float
    handedness: Optional[str]
    handedness_score: float
    palm_width: float
    reason: str


class ThresholdPolicy(NamedTuple):
    accept_threshold: float
    uncertain_margin: float
    source: str
    validated: bool
    validation_far: Optional[float]
    validation_frr: Optional[float]
    note: str


def _distance(points: Dict[int, Tuple[float, float]], left: int, right: int) -> float:
    return math.hypot(
        points[left][0] - points[right][0],
        points[left][1] - points[right][1],
    )


def extract_features(landmarks: Landmarks) -> FeatureVector:
    """Extract palm aspect, finger segments, thumb segments, and palm spread.

    Ratios are normalized by distance between index and pinky MCPs. This is
    scale and in-plane rotation tolerant, but 2D perspective, occlusion,
    detector noise, and similar hand proportions remain limitations.
    """
    validated = validate_landmarks(landmarks)
    points = {
        landmark_id: (float(point[0]), float(point[1]))
        for landmark_id, point in validated.items()
    }
    palm_width = _distance(points, 5, 17)
    if palm_width < config.MIN_PALM_WIDTH_PX:
        raise LandmarkError("palm width is too small for hand feature extraction")

    values: List[float] = [_distance(points, 0, 9) / palm_width]
    for ids in (
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    ):
        values.extend(
            _distance(points, ids[index], ids[index + 1]) / palm_width
            for index in range(3)
        )
    values.extend(
        _distance(points, left, right) / palm_width
        for left, right in ((5, 9), (9, 13), (13, 17))
    )
    values.extend(
        _distance(points, 0, landmark_id) / palm_width
        for landmark_id in (5, 9, 13, 17)
    )
    if len(values) != FEATURE_COUNT or not all(math.isfinite(value) for value in values):
        raise LandmarkError("hand feature extraction produced invalid values")
    return tuple(values)


def create_profile(landmark_frames: Iterable[Landmarks], handedness: str) -> Profile:
    """Build a local profile from many frames; persist only derived features."""
    return create_profile_from_features(
        [extract_features(frame) for frame in landmark_frames], handedness
    )


def create_profile_from_features(
    feature_samples: Iterable[Sequence[float]], handedness: str
) -> Profile:
    if handedness not in ("Left", "Right"):
        raise ValueError("handedness must be Left or Right")
    raw_samples = [list(sample) for sample in feature_samples]
    if any(
        isinstance(value, bool)
        for sample in raw_samples
        for value in sample
    ):
        raise ValueError("feature samples cannot contain boolean values")
    samples = [[float(value) for value in sample] for sample in raw_samples]
    if len(samples) < config.MIN_ENROLLMENT_SAMPLES:
        raise ValueError(
            "at least {} valid frames are required".format(config.MIN_ENROLLMENT_SAMPLES)
        )
    if any(
        len(sample) != FEATURE_COUNT
        or not all(math.isfinite(value) for value in sample)
        for sample in samples
    ):
        raise ValueError("feature samples have invalid values or dimensions")
    return {"schema_version": FEATURE_VERSION, "handedness": handedness, "features": samples}


def create_profile_from_hand_features(
    samples_by_side: Dict[str, Iterable[Sequence[float]]]
) -> Profile:
    """Create one profile containing separate templates for either/both hands."""
    if not isinstance(samples_by_side, dict) or not samples_by_side:
        raise ValueError("at least one hand side must be enrolled")
    normalized: Dict[str, List[List[float]]] = {}
    for side, samples in samples_by_side.items():
        single = create_profile_from_features(samples, side)
        normalized[side] = single["features"]
    primary_side = "Right" if "Right" in normalized else "Left"
    profile = {
        "schema_version": FEATURE_VERSION,
        "handedness": primary_side,
        "features": normalized.pop(primary_side),
    }
    if normalized:
        profile["additional_hands"] = normalized
    return profile


def profile_handednesses(profile: Profile) -> Tuple[str, ...]:
    validated = validate_profile(profile)
    sides = [validated["handedness"]]
    sides.extend(sorted(validated.get("additional_hands", {}).keys()))
    return tuple(sides)


def _profile_features(profile: Profile, handedness: Optional[str] = None) -> List[List[float]]:
    validated = validate_profile(profile)
    side = validated["handedness"] if handedness is None else handedness
    if side == validated["handedness"]:
        return validated["features"]
    try:
        return validated["additional_hands"][side]
    except KeyError as exc:
        raise ValueError("profile has no enrolled {} hand".format(side)) from exc


def validate_profile(profile: Profile) -> Profile:
    if not isinstance(profile, dict) or profile.get("schema_version") != FEATURE_VERSION:
        raise ValueError("unsupported or malformed hand profile")
    if profile.get("handedness") not in ("Left", "Right"):
        raise ValueError("profile handedness must be Left or Right")
    side_samples = {profile["handedness"]: profile.get("features")}
    additional = profile.get("additional_hands", {})
    if not isinstance(additional, dict):
        raise ValueError("additional hand templates must be an object")
    if any(side not in ("Left", "Right") or side in side_samples for side in additional):
        raise ValueError("additional hand sides must be unique Left/Right values")
    side_samples.update(additional)
    for side, samples in side_samples.items():
        if not isinstance(samples, list) or len(samples) < config.MIN_ENROLLMENT_SAMPLES:
            raise ValueError("profile does not contain enough {} hand samples".format(side))
        for sample in samples:
            if (
                not isinstance(sample, list)
                or len(sample) != FEATURE_COUNT
                or not all(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                    for value in sample
                )
            ):
                raise ValueError("profile contains an invalid feature vector")
    return profile


def profile_center(profile: Profile, handedness: Optional[str] = None) -> FeatureVector:
    validated = validate_profile(profile)
    samples = _profile_features(validated, handedness)
    return tuple(
        float(median(sample[index] for sample in samples))
        for index in range(FEATURE_COUNT)
    )


def feature_distance(left: Sequence[float], right: Sequence[float]) -> float:
    """Return RMS distance over normalized coordinates; lower is closer."""
    if len(left) != FEATURE_COUNT or len(right) != FEATURE_COUNT:
        raise ValueError("feature vectors have the wrong size")
    if not all(math.isfinite(float(value)) for value in tuple(left) + tuple(right)):
        raise ValueError("feature vectors must contain finite numbers")
    return math.sqrt(
        sum((float(a) - float(b)) ** 2 for a, b in zip(left, right)) / FEATURE_COUNT
    )


def match_score(
    profile: Profile, landmarks: Landmarks, handedness: Optional[str] = None
) -> float:
    """Return a score only; this function deliberately has no decision threshold."""
    return match_score_features(profile, extract_features(landmarks), handedness)


def match_score_features(
    profile: Profile, features: Sequence[float], handedness: Optional[str] = None
) -> float:
    return feature_distance(profile_center(profile, handedness), features)


def handedness_eligible(profile: Profile, label: Optional[str], score: float) -> bool:
    """Use MediaPipe handedness only as a candidate-side filter."""
    return (
        label in profile_handednesses(profile)
        and math.isfinite(float(score))
        and float(score) >= config.HAND_SIDE_CONFIDENCE_MIN
    )


def _write_json_atomic(payload: Dict[str, Any], destination: str) -> None:
    directory = os.path.dirname(os.path.abspath(destination))
    os.makedirs(directory, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, delete=False
        ) as output:
            temp_path = output.name
            json.dump(payload, output, separators=(",", ":"))
            output.write("\n")
        os.replace(temp_path, destination)
        try:
            os.chmod(destination, 0o600)
        except OSError:
            # Windows ACLs are inherited from the containing directory.
            pass
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def save_profile(profile: Profile, path: Optional[str] = None) -> None:
    """Atomically save a validated numeric profile, never images or landmarks."""
    validated = validate_profile(profile)
    destination = os.fspath(path or config.PRIVATE_PROFILE_PATH)
    _write_json_atomic(validated, destination)


def load_profile(path: Optional[str] = None) -> Profile:
    source = os.fspath(path or config.PRIVATE_PROFILE_PATH)
    with open(source, "r", encoding="utf-8") as profile_file:
        return validate_profile(json.load(profile_file))


def delete_profile(path: Optional[str] = None) -> bool:
    source = os.fspath(path or config.PRIVATE_PROFILE_PATH)
    try:
        os.unlink(source)
    except FileNotFoundError:
        return False
    return True


def scaled_guide_box(
    frame_shape: Sequence[int],
    base_box: Tuple[int, int, int, int] = config.ENROLLMENT_GUIDE_BOX,
) -> Tuple[float, float, float, float]:
    """Scale the 640x480 enrollment guide rectangle to the active frame size."""
    height, width = float(frame_shape[0]), float(frame_shape[1])
    if height <= 0 or width <= 0:
        return tuple(float(value) for value in base_box)
    scale_x = width / float(config.CAMERA_WIDTH)
    scale_y = height / float(config.CAMERA_HEIGHT)
    return (
        base_box[0] * scale_x,
        base_box[1] * scale_y,
        base_box[2] * scale_x,
        base_box[3] * scale_y,
    )


def assess_observation(
    landmarks: Landmarks, min_palm_width: Optional[float] = None
) -> ObservationAssessment:
    """Validate hand geometry and verify minimum palm scale before matching."""
    min_width = config.MIN_MATCH_PALM_WIDTH_PX if min_palm_width is None else float(min_palm_width)
    try:
        points = validate_landmarks(landmarks)
        palm_width = _distance(
            {k: (float(v[0]), float(v[1])) for k, v in points.items()}, 5, 17
        )
        if palm_width < min_width:
            return ObservationAssessment(
                False, palm_width, 0.0, "Hand too small or distant", None
            )
        features = extract_features(landmarks)
    except LandmarkError as exc:
        return ObservationAssessment(False, 0.0, 0.0, str(exc), None)
    return ObservationAssessment(True, palm_width, features[0], "Valid observation", features)


def assess_enrollment_sample(
    landmarks: Landmarks,
    handedness: Optional[str],
    handedness_score: float,
    expected_side: Optional[str] = None,
    frame_shape: Optional[Sequence[int]] = None,
    guide_box: Tuple[int, int, int, int] = config.ENROLLMENT_GUIDE_BOX,
) -> Tuple[bool, str, Optional[FeatureVector]]:
    """Verify hand pose, framing, scale, and handedness before accepting an enrollment sample."""
    try:
        points = validate_landmarks(landmarks)
    except LandmarkError:
        return False, "Keep your full hand inside the camera view", None

    if handedness not in ("Left", "Right") or not math.isfinite(float(handedness_score)):
        return False, "Hand side uncertain; face open palm toward camera", None
    if float(handedness_score) < config.HAND_SIDE_CONFIDENCE_MIN:
        return False, "Hand side uncertain; face open palm toward camera", None
    if expected_side is not None and handedness != expected_side:
        return (
            False,
            "Wrong hand ({}); show your {} hand (E restart)".format(
                handedness, expected_side
            ),
            None,
        )

    float_points = {k: (float(v[0]), float(v[1])) for k, v in points.items()}
    palm_width = _distance(float_points, 5, 17)
    if palm_width < config.MIN_ENROLLMENT_PALM_WIDTH_PX:
        return False, "Move hand closer to the camera", None
    if palm_width > config.MAX_ENROLLMENT_PALM_WIDTH_PX:
        return False, "Move hand slightly back from the camera", None

    if frame_shape is not None and len(frame_shape) >= 2:
        x1, y1, x2, y2 = scaled_guide_box(frame_shape, guide_box)
        wrist_x, wrist_y = float_points[0]
        mid_mcp_x, mid_mcp_y = float_points[9]
        if not (x1 <= wrist_x <= x2 and y1 <= wrist_y <= y2 and x1 <= mid_mcp_x <= x2 and y1 <= mid_mcp_y <= y2):
            return False, "Center your hand inside the guide box", None

    if is_fist(landmarks):
        return False, "Open your hand and extend fingers", None
    folded_count = sum(1 for folded in finger_fold_states(landmarks).values() if folded)
    if folded_count > config.MAX_ENROLLMENT_FOLDED_FINGERS:
        return False, "Open your hand and extend fingers", None

    try:
        features = extract_features(landmarks)
    except LandmarkError:
        return False, "Keep palm facing camera", None

    palm_aspect = features[0]
    if (
        palm_aspect < config.MIN_FRONTAL_PALM_ASPECT
        or palm_aspect > config.MAX_FRONTAL_PALM_ASPECT
    ):
        return False, "Keep palm facing camera (avoid edge-on tilt)", None

    return True, "Good! Keep palm open; slowly tilt and vary distance", features


def profile_dispersion(profile: Profile) -> Tuple[float, float, float]:
    """Return (median, MAD, p90) feature distance of enrolled samples from profile center."""
    validated = validate_profile(profile)
    distances = []
    for side in profile_handednesses(validated):
        center = profile_center(validated, side)
        distances.extend(
            feature_distance(center, sample)
            for sample in _profile_features(validated, side)
        )
    distances.sort()
    med = float(median(distances))
    mad = float(median(abs(distance - med) for distance in distances))
    p90_index = min(len(distances) - 1, int(0.9 * (len(distances) - 1)))
    return med, mad, float(distances[p90_index])


def is_enrollment_consistent(
    feature_samples: Iterable[Sequence[float]], handedness: str
) -> Tuple[bool, str]:
    """Reject erratic enrollment captures whose feature spread exceeds safety limits."""
    profile = create_profile_from_features(feature_samples, handedness)
    med, mad, p90 = profile_dispersion(profile)
    if med > config.MAX_ENROLLMENT_MEDIAN_SPREAD:
        return (
            False,
            "Enrollment samples were inconsistent (spread {:.3f}); please re-enroll steadily".format(
                med
            ),
        )
    provisional_bound = max(p90 * 1.25, med + 3.0 * mad)
    if provisional_bound > config.PROVISIONAL_THRESHOLD_MAX:
        return (
            False,
            "Enrollment variation is too wide for the provisional matcher "
            "(p90 {:.3f}); hold a steady open hand and re-enroll".format(p90),
        )
    return True, "Enrollment sample consistency verified"


def validate_calibration(calibration: Dict[str, Any]) -> Dict[str, Any]:
    """Validate an evaluation calibration payload without allowing biometric claims."""
    if not isinstance(calibration, dict) or calibration.get("schema_version") != CALIBRATION_VERSION:
        raise ValueError("unsupported or malformed calibration payload")
    if calibration.get("biometric_claim") is not False:
        raise ValueError("calibration payload cannot claim biometric authentication")
    if calibration.get("approved_for_private_control") is not True:
        raise ValueError("calibration payload is not approved for use")
    handedness = calibration.get("handedness")
    if handedness is not None and handedness not in ("Left", "Right"):
        raise ValueError("calibration handedness must be Left, Right, or None")

    for key in ("threshold", "uncertain_margin", "validation_false_accept_rate", "validation_false_reject_rate"):
        value = calibration.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("calibration field {} must be finite".format(key))
    if float(calibration["threshold"]) < 0 or float(calibration["uncertain_margin"]) < 0:
        raise ValueError("calibration thresholds must be non-negative")
    for rate_key in ("validation_false_accept_rate", "validation_false_reject_rate"):
        rate = float(calibration[rate_key])
        if rate < 0.0 or rate > 1.0:
            raise ValueError("calibration rate {} must be in [0, 1]".format(rate_key))
    impostor_people = calibration.get("validation_impostor_people")
    if isinstance(impostor_people, bool) or not isinstance(impostor_people, int) or impostor_people < 3:
        raise ValueError("calibration requires at least three validation impostor participants")
    return calibration


def save_calibration(calibration: Dict[str, Any], path: Optional[str] = None) -> None:
    validated = validate_calibration(calibration)
    destination = os.fspath(path or config.PRIVATE_CALIBRATION_PATH)
    _write_json_atomic(validated, destination)


def load_calibration(path: Optional[str] = None) -> Dict[str, Any]:
    source = os.fspath(path or config.PRIVATE_CALIBRATION_PATH)
    with open(source, "r", encoding="utf-8") as calibration_file:
        return validate_calibration(json.load(calibration_file))


def resolve_threshold_policy(
    profile: Profile,
    explicit_threshold: Optional[float] = None,
    calibration_path: Optional[str] = None,
) -> ThresholdPolicy:
    """Resolve explicit, empirical calibration, or dispersion-bounded provisional policy."""
    if (
        explicit_threshold is not None
        and not isinstance(explicit_threshold, bool)
        and isinstance(explicit_threshold, (int, float))
        and math.isfinite(float(explicit_threshold))
        and float(explicit_threshold) >= 0
    ):
        return ThresholdPolicy(
            float(explicit_threshold),
            config.PROVISIONAL_UNCERTAIN_MARGIN,
            "configured",
            False,
            None,
            None,
            "Configured threshold (provisional unless paired with real evaluation)",
        )

    try:
        calibration = load_calibration(calibration_path)
    except (OSError, ValueError):
        calibration = None

    if calibration is not None and calibration.get("handedness") in (
        None,
        *profile_handednesses(profile),
    ):
        far = float(calibration["validation_false_accept_rate"])
        frr = float(calibration["validation_false_reject_rate"])
        return ThresholdPolicy(
            float(calibration["threshold"]),
            float(calibration["uncertain_margin"]),
            "calibrated",
            True,
            far,
            frr,
            "Measured accidental-filter calibration (FAR {:.1%}, FRR {:.1%}; not biometric auth)".format(
                far, frr
            ),
        )

    med, mad, p90 = profile_dispersion(profile)
    dispersion_bound = max(p90 * 1.25, med + 3.0 * mad)
    if dispersion_bound > config.PROVISIONAL_THRESHOLD_MAX:
        raise ValueError(
            "saved profile variation exceeds the provisional matcher bound; re-enroll"
        )
    provisional = min(
        config.PROVISIONAL_THRESHOLD_MAX,
        max(config.PROVISIONAL_THRESHOLD_MIN, dispersion_bound),
    )
    return ThresholdPolicy(
        provisional,
        config.PROVISIONAL_UNCERTAIN_MARGIN,
        "provisional",
        False,
        None,
        None,
        "Provisional filter (unvalidated - run tools/evaluate_hand_matching.py)",
    )


def evaluate_detection_match(
    profile: Profile,
    detection: Any,
    accept_threshold: float,
    uncertain_margin: float = 0.0,
    score_fn: Optional[Callable[[Profile, Landmarks], float]] = None,
) -> MatchAssessment:
    """Classify one detected hand as confident match, uncertain, non-match, or invalid."""
    threshold = float(accept_threshold)
    uncertain_threshold = threshold + max(0.0, float(uncertain_margin))
    label = getattr(detection, "handedness", None)
    side_score = getattr(detection, "handedness_score", 0.0)

    if not math.isfinite(threshold) or threshold < 0:
        return MatchAssessment(
            MATCH_INVALID, None, threshold, uncertain_threshold, label, 0.0, 0.0, "Invalid match threshold"
        )

    observation = assess_observation(getattr(detection, "landmarks", None))
    if not observation.valid or observation.features is None:
        return MatchAssessment(
            MATCH_INVALID,
            None,
            threshold,
            uncertain_threshold,
            label,
            float(side_score) if math.isfinite(float(side_score)) else 0.0,
            observation.palm_width,
            observation.reason,
        )

    confidence = float(side_score)
    if (
        label not in ("Left", "Right")
        or not math.isfinite(confidence)
        or confidence < config.HAND_SIDE_CONFIDENCE_MIN
    ):
        return MatchAssessment(
            MATCH_UNCERTAIN,
            None,
            threshold,
            uncertain_threshold,
            label,
            confidence if math.isfinite(confidence) else 0.0,
            observation.palm_width,
            "Hand tracking/side confidence is too low",
        )

    if label not in profile_handednesses(profile):
        return MatchAssessment(
            MATCH_NONE,
            None,
            threshold,
            uncertain_threshold,
            label,
            confidence,
            observation.palm_width,
            "Hand side {} is not enrolled (enrolled: {})".format(
                label, ", ".join(profile_handednesses(profile))
            ),
        )

    if (
        observation.palm_aspect < config.MIN_FRONTAL_PALM_ASPECT
        or observation.palm_aspect > config.MAX_FRONTAL_PALM_ASPECT
    ):
        return MatchAssessment(
            MATCH_UNCERTAIN,
            None,
            threshold,
            uncertain_threshold,
            label,
            confidence,
            observation.palm_width,
            "Hand angle is too edge-on to verify geometry",
        )

    try:
        score = (
            float(score_fn(profile, detection.landmarks))
            if score_fn is not None
            else match_score_features(profile, observation.features, handedness=label)
        )
    except (LandmarkError, ValueError) as exc:
        return MatchAssessment(
            MATCH_INVALID,
            None,
            threshold,
            uncertain_threshold,
            label,
            confidence,
            observation.palm_width,
            str(exc),
        )

    if not math.isfinite(score):
        return MatchAssessment(
            MATCH_INVALID,
            None,
            threshold,
            uncertain_threshold,
            label,
            confidence,
            observation.palm_width,
            "Match score is non-finite",
        )

    if score <= threshold:
        return MatchAssessment(
            MATCH_CONFIDENT,
            score,
            threshold,
            uncertain_threshold,
            label,
            confidence,
            observation.palm_width,
            "Matched enrolled hand",
        )
    if score <= uncertain_threshold:
        return MatchAssessment(
            MATCH_UNCERTAIN,
            score,
            threshold,
            uncertain_threshold,
            label,
            confidence,
            observation.palm_width,
            "Match score is in the uncertain band",
        )
    return MatchAssessment(
        MATCH_NONE,
        score,
        threshold,
        uncertain_threshold,
        label,
        confidence,
        observation.palm_width,
        "Hand geometry does not match enrolled profile",
    )
