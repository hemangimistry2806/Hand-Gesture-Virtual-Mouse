# SecureSight: Baseline Behavior of the Original `Mouse.py`

Status: DRAFT v0.4 (clarifies M1 parity, failure handling, and test expectations)
Location in repo: `docs/BASELINE_BEHAVIOR.md`
Source: original `Mouse.py` (single file, preserved unchanged as the baseline).

Purpose: define what "parity" means for milestone M1. The refactored controller
must reproduce section 2 exactly, except for the fixes listed in section 4.

## 1. Pipeline

`cv2.VideoCapture(0)` at 640x480, then `cv2.flip(img, 1)` (mirrored **before**
MediaPipe runs), then MediaPipe Hands, then gesture checks, then PyAutoGUI.
Everything runs in one `while True` loop with no threads.

## 2. Behavior to preserve

| Item | Baseline |
|---|---|
| Hands tracked | `max_num_hands=1`, detection and tracking confidence 0.7 |
| Handedness | **Not used** anywhere |
| Cursor point | Midpoint of index tip (8) and middle tip (12) |
| Active box | 640x480 frame with a 100 px margin (`FRAME_R`), mapped linearly to full screen |
| Smoothing | Move 1/7 of the remaining distance per frame (`SMOOTHING = 7`) |
| Jitter filter | Ignore moves under 5 screen px (`JITTER_THRESHOLD`) |
| Left click | Thumb tip (4) to index tip (8) distance under 40 px |
| Right click | Thumb tip (4) to middle tip (12) distance under 40 px (only if left is not triggered) |
| Any pose moves the cursor | Yes. There is no pointing-pose requirement. |
| Exit | Hold fist for 2 s, or press `q` in the preview window |
| Preview | OpenCV window with landmarks, control box, FPS, fist countdown |
| Held buttons | **None.** `pyautogui.click` is atomic, no drag, no `mouseDown`. |

M1 preserves `max_num_hands=1`. Each detected hand must have a separate
landmark collection; never combine landmarks from multiple hands into one
gesture input. Any hand switching must be explicit and observable. Two-hand
tracking is required in M2 by `STATE_MACHINE.md` v0.4 section 6, case C.

## 3. Findings

| ID | Severity | Finding | Consequence |
|---|---|---|---|
| B1 | Medium | Thumb test `x4 < x3 or x4 > x3` is true unless the x values are equal | `is_fist` effectively checks only the four fingers |
| B2 | Medium | Finger-fold test compares y of tip and PIP, which assumes an upright hand | A hand pointing downward reads as a fist |
| B3 | **High** | `holding_fist` is reset only inside the `if lmList` branch | Make a fist, drop the hand out of view, return later: the old timer is still running, so the next fist can exit **instantly** |
| B4 | **High** | `if not success: continue` skips `imshow` and `waitKey` | With a dead camera the loop spins forever and **`q` cannot quit** |
| B5 | **High** | Bare `except: pass` around `moveTo`; no handler around `click` | Swallows every error, preventing the controller from stopping safely |
| B6 | High | `pyautogui.FAILSAFE = False`, no replacement emergency stop | No escape except the fist or `q` |
| B7 | **High** | Pinch clicks repeat each loop and `time.sleep(0.2)` blocks the whole loop | Repeated clicks while pinched; tracking, display and (later) lease heartbeat freeze for 0.2 s per click |
| B8 | Medium | `pyautogui.PAUSE` is never set; its default is 0.1 s per call | Throttles movement and clicks. Measure it. |
| B9 | Medium | Smoothing state starts at `pX, pY = 0, 0` | The first detection sweeps the cursor in from the top-left corner |
| B10 | Medium | Click threshold is in camera pixels | Not scale-invariant: it behaves differently near versus far from the camera |
| B11 | Low (verify) | Left click is thumb-to-**index**, and the index tip is half of the cursor midpoint | Pinching likely nudges the cursor off its target. Check on the real camera. |
| B12 | Design | Any hand pose moves the cursor | This is the root of the bystander problem; a pose gate could be added later |
| B13 | Low | Dependencies are unpinned | Pin the versions that run on your machine, since MediaPipe's API changes between releases |

## 4. Parity policy for M1

- **Keep** everything in section 2, including `max_num_hands=1`,
  `pyautogui.FAILSAFE = False`, and the existing two-second fist exit.
- **Fix, with tests:** B1, B2, B3, B4, B5, B7, B9. These are bugs, not behavior.
  - **B2 acceptance coverage:** test upright, downward-pointing, and rotated
    hands, each with open and folded fingers. Include partially folded fingers
    and different hand sizes. Candidate approaches may evaluate MCP/PIP/DIP/tip
    relationships, relative joint angles, or normalized hand-relative landmark
    geometry. Compare candidates using recorded landmark fixtures. Select an
    approach based on its ability to distinguish open hands from fists across
    the tested orientations. Where practical, keep separate development and
    validation fixtures; evaluate false positives and false negatives on both,
    rather than optimizing only for development fixtures. No final formula is
    prescribed here, and this is a documentation requirement, not an
    implementation.
  - **B4 camera failure:** a failed read must not cause a busy retry loop. Keep
    polling the `q` key during a five-second recovery window and attempt to
    reopen the camera during that window. If the camera recovers, resume normal
    operation. If recovery fails, report an error, release resources, close
    windows, and exit non-zero. If `q` is pressed, exit normally. Cleanup must
    occur on every exit path.
  - **B5 execution failure:** surface mouse execution errors, do not swallow
    them, and perform no further mouse actions during that controller run after
    an execution failure. Do not resume automatically on later frames. Terminate
    the application run with a non-zero status. Guarantee camera release, window
    closure, and cleanup on this and all other exit paths. M1 does not implement
    T9 or claim a transition to `LOCKED`; recovery requires a separately reviewed
    and tested design.
  - **B7 click edges:** trigger one click when the relevant pinch distance first
    falls below 40 px. Do not trigger again until that pinch releases above a
    separate release threshold. Approximately 50 px is a proposed release
    threshold represented by a separate configuration value; its final value
    requires fixture testing. Left and right pinches maintain independent edge
    state. If both pinches are active, left click has priority and the right
    pinch remains suppressed while left has priority. Releasing the left pinch
    while the right pinch remains held must not trigger a right click. The right
    pinch becomes eligible again only after it has independently released above
    its release threshold and is pressed again. No `time.sleep` in the main
    loop; holding a pinch does not repeat clicks. A double-click requires release
    followed by a new pinch. This non-repeating behavior is an intentional M1
    change.
  - **B9 smoothing initialization:** seed smoothing from the first valid
    detection after controller startup; do not initialize at `(0, 0)`. M1 does
    not re-seed after hand loss or reacquisition. Re-seeding after suspension
    belongs to M2.
- **Measure only, no behavior change in M1:** B8 (measure the effect of
  `PAUSE`), B10. Changes need separate approval after measurement.
- **Defer:** B6, B11, B12, B13. M1 retains `FAILSAFE = False` and does not
  implement T9 or claim to transition to a locked state.
- **M2:** `FAILSAFE = True` and T9 lock-on-execution-failure policy belong to
  M2 and require a state-machine decision. Do not implement them in M1.

## 5. Decisions this code forces

1. **Hand count.** M1 preserves `max_num_hands=1`. Two-hand tracking is required
   in M2 by `STATE_MACHINE.md` v0.4 section 6, case C. Each detected hand must have its own landmark
   collection; never combine landmarks from multiple hands in one gesture input.
   Hand switching must be explicit and observable.
2. **Mirroring.** MediaPipe expects selfie-mirrored input, and this code flips
   before processing, so the label should match the user's physical hand. Verify by
   holding up your right hand and printing the label.
3. **FAILSAFE and execution errors.** M1 keeps `pyautogui.FAILSAFE = False`,
   surfaces execution failures, stops further mouse actions for that run, and
   exits non-zero with guaranteed cleanup. M1 does not implement T9. M2 owns
   `FAILSAFE = True` and lock-state behavior.
4. **Exit and emergency stop are separate.** In M1, `q` exits the application
   and the existing two-second fist exit is preserved. Ctrl+Shift+F12 is a
   proposed M2 emergency-stop hotkey pending verification; F12 may be reserved
   by Windows or another application. An M2 emergency stop transitions to
   `LOCKED` and does not automatically terminate the application. The Windows
   global-hotkey implementation method remains undecided.
5. **Smoothing initialization.** Seed from the first valid detection after
   controller startup (B9). Do not add hand-loss/reacquisition re-seeding in
   M1; re-seeding after suspension belongs to M2.

## 6. Gesture proposals (not decided)

Gestures only need to differ from gestures **active in the same state**. While
`PRIVATE_DISENGAGED` nothing is active, so the engage gesture cannot collide
with a mouse gesture.

| Purpose | Proposal | Why | Risk |
|---|---|---|---|
| Engage (T2) | Open palm, all five fingers extended, held `ENGAGE_HOLD` (1 s), on the configured hand | Deliberate, easy, no clash with pinch or fist | Palm detection must be assessed across hand orientations |
| Lock (T9) | The existing fist, held about 1.5 s, after fixing B1 to B3 | Already your muscle memory; a false positive only locks, which is the safe direction | Clenching at rest. The hold time debounces it. |

These gesture proposals remain undecided and out of M1 scope. Validate any
selected gesture with **recorded landmark fixtures** (21 landmarks per frame,
saved to disk). Build a confusion check: no fixture of one gesture may trigger
another active gesture.

## 7. Still open

- Ctrl+Shift+F12 is a proposed M2 emergency-stop hotkey pending verification,
  not a finalized or implemented feature. F12 may be reserved by Windows or
  other applications. The Windows global-hotkey implementation method remains
  undecided.
- Whether to approve the gesture proposals in section 6 and how they map to the
  full state machine.
- The state-machine specification's open decisions, including T9,
  `FAILSAFE = True`, recovery from a locked state, and the global-hotkey
  implementation, are listed in `STATE_MACHINE.md` v0.4 section 10.
- How explicit hand switching should work under future multi-hand tracking.
