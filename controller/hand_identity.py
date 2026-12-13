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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import config
from .gesture_engine import LandmarkError, validate_landmarks

FEATURE_VERSION = 1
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


def validate_profile(profile: Profile) -> Profile:
    if not isinstance(profile, dict) or profile.get("schema_version") != FEATURE_VERSION:
        raise ValueError("unsupported or malformed hand profile")
    if profile.get("handedness") not in ("Left", "Right"):
        raise ValueError("profile handedness must be Left or Right")
    samples = profile.get("features")
    if not isinstance(samples, list) or len(samples) < config.MIN_ENROLLMENT_SAMPLES:
        raise ValueError("profile does not contain enough feature samples")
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


def profile_center(profile: Profile) -> FeatureVector:
    validated = validate_profile(profile)
    return tuple(
        float(median(sample[index] for sample in validated["features"]))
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


def match_score(profile: Profile, landmarks: Landmarks) -> float:
    """Return a score only; this function deliberately has no decision threshold."""
    return match_score_features(profile, extract_features(landmarks))


def match_score_features(profile: Profile, features: Sequence[float]) -> float:
    return feature_distance(profile_center(profile), features)


def handedness_eligible(profile: Profile, label: Optional[str], score: float) -> bool:
    """Use MediaPipe handedness only as a candidate-side filter."""
    return (
        label == profile["handedness"]
        and math.isfinite(float(score))
        and float(score) >= config.HAND_SIDE_CONFIDENCE_MIN
    )


def save_profile(profile: Profile, path: Optional[str] = None) -> None:
    """Atomically save a validated numeric profile, never images or landmarks."""
    validated = validate_profile(profile)
    destination = os.fspath(path or config.PRIVATE_PROFILE_PATH)
    directory = os.path.dirname(os.path.abspath(destination))
    os.makedirs(directory, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, delete=False
        ) as output:
            temp_path = output.name
            json.dump(validated, output, separators=(",", ":"))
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
