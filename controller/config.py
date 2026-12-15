"""Baseline constants and provisional gesture-engine configuration."""

from pathlib import Path

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FRAME_MARGIN = 100
PRIVATE_CONTROL_MARGIN = 30
PUBLIC_CONTROL_MARGIN = 30
MAX_NUM_HANDS = 1
SMOOTHING = 7
JITTER_THRESHOLD = 5
CLICK_THRESHOLD = 40

# Avoid PyAutoGUI's 100 ms default delay, which caps a 21 FPS loop near 10 updates/s.
PYAUTOGUI_PAUSE_S = 0.0
PUBLIC_CURSOR_SMOOTHING = 1.8
PUBLIC_CURSOR_JITTER_THRESHOLD = 3.0
PUBLIC_CURSOR_MEDIAN_WINDOW = 1

# Proposed hysteresis value; tune on landmark fixtures, NOT validated.
CLICK_RELEASE_THRESHOLD = 50
# Scale-aware pinch thresholds; provisional until real recorded-hand tuning.
CLICK_PINCH_ACTIVATION_PALM_RATIO = 0.50
CLICK_PINCH_RELEASE_PALM_RATIO = 0.62

# Provisional evaluation default, not a selected or validated winner.
FOLD_DETECTION_CANDIDATE = "joint_angle"
FOLD_DETECTION_CANDIDATES = ("joint_angle", "relative_distance")

# Candidate thresholds are starting points for fixture comparison, not validated.
JOINT_ANGLE_FOLD_THRESHOLD_DEGREES = 145.0
RELATIVE_DISTANCE_FOLD_RATIO = 1.25
THUMB_FOLD_PALM_WIDTH_RATIO = 0.55

# Proposed lower bound for usable palm width; not validated.
MIN_PALM_WIDTH_PX = 1.0

# Private mode operates as a local accidental-interference filter (NOT biometric
# authentication). PRIVATE_MATCH_THRESHOLD remains None until a multi-user
# evaluation sets a calibrated threshold; when None, a provisional threshold
# bounded by enrollment dispersion is used and clearly flagged in the UI.
PRIVATE_MODE_ENABLED = True
PRIVATE_MATCH_THRESHOLD = None
PRIVATE_PROFILE_PATH = Path(__file__).resolve().parents[1] / ".securesight" / "hand_profile.json"
PRIVATE_CALIBRATION_PATH = (
    Path(__file__).resolve().parents[1] / ".securesight" / "matching_calibration.json"
)
MIN_ENROLLMENT_SAMPLES = 30
ENROLLMENT_FRAME_STRIDE = 2
ENROLLMENT_GUIDE_BOX = (120, 60, 520, 430)
MIN_ENROLLMENT_PALM_WIDTH_PX = 30.0
MAX_ENROLLMENT_PALM_WIDTH_PX = 240.0
MIN_MATCH_PALM_WIDTH_PX = 15.0
MIN_FRONTAL_PALM_ASPECT = 0.65
MAX_FRONTAL_PALM_ASPECT = 2.45
MAX_ENROLLMENT_FOLDED_FINGERS = 1
MAX_ENROLLMENT_MEDIAN_SPREAD = 0.28
PROVISIONAL_THRESHOLD_MIN = 0.12
PROVISIONAL_THRESHOLD_MAX = 0.22
PROVISIONAL_UNCERTAIN_MARGIN = 0.04
PROVISIONAL_MULTI_HAND_MARGIN = 0.04
CONTINUITY_MIN_SCALE_RATIO = 0.55
CONTINUITY_MAX_SCALE_RATIO = 1.85
HAND_SIDE_CONFIDENCE_MIN = 0.7
PRIVATE_MAX_FRAME_AGE_SECONDS = 0.25
PRIVATE_HAND_LOSS_LOCK_SECONDS = 1.5
PRIVATE_FRAME_GAP_LOCK_SECONDS = 2.0
