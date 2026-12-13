"""Baseline constants and provisional gesture-engine configuration."""

from pathlib import Path

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FRAME_MARGIN = 100
MAX_NUM_HANDS = 1
SMOOTHING = 7
JITTER_THRESHOLD = 5
CLICK_THRESHOLD = 40

# Avoid PyAutoGUI's 100 ms default delay, which caps a 21 FPS loop near 10 updates/s.
PYAUTOGUI_PAUSE_S = 0.0
PUBLIC_CURSOR_SMOOTHING = 3.0
PUBLIC_CURSOR_JITTER_THRESHOLD = 5.0
PUBLIC_CURSOR_MEDIAN_WINDOW = 3

# Proposed hysteresis value; tune on landmark fixtures, NOT validated.
CLICK_RELEASE_THRESHOLD = 50
# Scale-aware pinch thresholds; provisional until real recorded-hand tuning.
CLICK_PINCH_ACTIVATION_PALM_RATIO = 0.42
CLICK_PINCH_RELEASE_PALM_RATIO = 0.55

# Provisional evaluation default, not a selected or validated winner.
FOLD_DETECTION_CANDIDATE = "joint_angle"
FOLD_DETECTION_CANDIDATES = ("joint_angle", "relative_distance")

# Candidate thresholds are starting points for fixture comparison, not validated.
JOINT_ANGLE_FOLD_THRESHOLD_DEGREES = 145.0
RELATIVE_DISTANCE_FOLD_RATIO = 1.25
THUMB_FOLD_PALM_WIDTH_RATIO = 0.55

# Proposed lower bound for usable palm width; not validated.
MIN_PALM_WIDTH_PX = 1.0

# Private mode remains disabled until a real-user validation report is reviewed.
PRIVATE_MODE_ENABLED = False
PRIVATE_MATCH_THRESHOLD = None
PRIVATE_PROFILE_PATH = Path(__file__).resolve().parents[1] / ".securesight" / "hand_profile.json"
MIN_ENROLLMENT_SAMPLES = 30
HAND_SIDE_CONFIDENCE_MIN = 0.7
PRIVATE_MAX_FRAME_AGE_SECONDS = 0.25
PRIVATE_HAND_LOSS_LOCK_SECONDS = 1.5
PRIVATE_FRAME_GAP_LOCK_SECONDS = 2.0
