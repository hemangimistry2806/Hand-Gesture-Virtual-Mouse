"""Baseline constants and provisional gesture-engine configuration."""

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FRAME_MARGIN = 100
MAX_NUM_HANDS = 1
SMOOTHING = 7
JITTER_THRESHOLD = 5
CLICK_THRESHOLD = 40

# Baseline PyAutoGUI per-call pause; retained unchanged for Step 1.1.
PYAUTOGUI_PAUSE_S = 0.1

# Proposed hysteresis value; tune on landmark fixtures, NOT validated.
CLICK_RELEASE_THRESHOLD = 50

# Provisional evaluation default, not a selected or validated winner.
FOLD_DETECTION_CANDIDATE = "joint_angle"
FOLD_DETECTION_CANDIDATES = ("joint_angle", "relative_distance")

# Candidate thresholds are starting points for fixture comparison, not validated.
JOINT_ANGLE_FOLD_THRESHOLD_DEGREES = 145.0
RELATIVE_DISTANCE_FOLD_RATIO = 1.25
THUMB_FOLD_PALM_WIDTH_RATIO = 0.55

# Proposed lower bound for usable palm width; not validated.
MIN_PALM_WIDTH_PX = 1.0
