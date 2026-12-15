# Original `Mouse.py` Behavior

Status: reference for Public mode and shared Private-mode gesture calculations.

Public mode launches `Mouse.py` directly in a separate Python process. The
baseline behavior below records the original implementation. Targeted fixes
add a three-sample median filter, 1/3 easing, a 5 px deadband, and remove
PyAutoGUI's 100 ms per-call delay. The fist classifier now uses the shared
rotation-tolerant candidate. Pinches are edge-triggered and scaled to palm
width; thresholds remain provisional pending recorded-hand tuning.

## Original behavior

| Item | Baseline |
|---|---|
| Camera | `cv2.VideoCapture(0)`, 640x480 |
| Preprocessing | Mirror frame before MediaPipe |
| Hands | One hand, detection/tracking confidence 0.7 |
| Handedness | Not used |
| Cursor point | Integer midpoint of index tip (8) and middle tip (12) |
| Active box | 640x480 with 100 px margin, mapped linearly to the desktop |
| Smoothing | Move 1/7 of remaining distance per frame |
| Jitter | Ignore moves of 5 screen pixels or less |
| Left click | Thumb tip (4) to index tip (8) under 40 camera pixels |
| Right click | Thumb tip (4) to middle tip (12) under 40 pixels, if left is not active |
| Cursor pose | Any pose moves the cursor |
| Exit | Hold a fist for 2 seconds, or press `q` |
| PyAutoGUI | `FAILSAFE = False`; default `PAUSE = 0.1` seconds |
| Held buttons | None; clicks are atomic |

## Known baseline issues

| ID | Issue | Effect |
|---|---|---|
| B1 | Thumb test compares x against the preceding joint with `< or >` | It is true for almost every non-equal pair |
| B2 | Finger-fold rule compares y coordinates | It assumes an upright hand |
| B3 | Fist hold timer does not reset when the hand disappears | A later fist can exit immediately |
| B4 | Failed camera reads skip key polling | The application can spin and `q` cannot exit |
| B5 | Mouse movement errors are swallowed | Execution failure can go unnoticed |
| B7 | Pinch click repeats and sleeps in the loop | Held pinches repeat and block the preview |
| B9 | Smoothing starts at `(0, 0)` | First cursor movement sweeps from the screen corner |

## Shared Private controller calculations

The separate Private controller uses the pure `gesture_engine.py` calculations:

- B1 uses a scale-relative thumb relation; it remains a candidate geometry rule.
- B2 keeps two selectable candidate classifiers. Neither is declared a winner;
  synthetic tests are not recorded-hand validation.
- B3 resets fist timing on missing hands and rejects decreasing timestamps.
- B4 keeps polling quit keys during camera recovery and exits cleanly on timeout.
- B5 surfaces failures, prohibits later mouse actions for that run, and exits
  non-zero after cleanup.
- B7 emits one click per pinch edge in both modes, with independent left/right
  state and left priority. The activation/release ratios are provisional.
- B9 seeds smoothing from the first valid mapped position. Private suspension
  resets smoothing, click-edge state, and fist timing, and synchronizes pinch
  state upon verified resumption to prevent stale clicks.

The controller keeps `CLICK_RELEASE_THRESHOLD = 50` as the fallback for calls
without palm width. Normal gesture control uses provisional activation and
release ratios of 0.42 and 0.55 times palm width. These ratios and
`MIN_PALM_WIDTH_PX = 1.0` remain proposed, not validated. The original
PyAutoGUI pause default was 0.1 seconds; it is now set to 0.0 for Public and
Private mouse actions so the camera loop is not throttled by a fixed delay.
