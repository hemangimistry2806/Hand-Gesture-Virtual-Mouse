# SecureSight Local Modes and Private Hand Control

Status: current product design; Python-only, single-user, locally deployed.

## Product boundary

SecureSight offers two user-facing modes: **Public** and **Private**. It does
not use WebAuthn, passkeys, Node.js, Express, SQLite, HMAC leases, IPC, cloud
services, face recognition, or a multi-user account service. The internal
fixture and validation tools are development tools, not application screens.

Public mode launches the current branch's `Mouse.py` as a separate Python
process. The file includes earlier committed cursor and pinch changes
(`e78b1ae`); this Private-mode work leaves it untouched. Private mode uses the
Python camera, tracker, gesture calculations, and mouse executor so a
hand-selection gate can suspend actions whenever matching is absent, uncertain,
or ambiguous.

## User flows

### Public

1. The launcher asks the user to choose Public (`1`), Private (`2`), or Exit (`q`).
2. Public starts the repository's original `Mouse.py` with the current Python
   interpreter and repository root as its working directory.
3. The original preview, gestures, exits, and mouse behavior remain in effect.

### Private

1. If no valid profile exists at `.securesight/hand_profile.json` (or if the
   stored file is corrupted), Private mode enters enrollment and notifies the user.
2. Enrollment draws a guide box and checks per-frame observation quality:
   one or two hands detected separately, handedness confidence `>= 0.7`,
   stable side labels,
   palm width in `[30, 240]` px, wrist and middle MCP inside the guide box,
   open hand (`<= 1` folded finger and not a fist), and frontal palm aspect
   ratio in `[0.65, 2.45]` before sampling at least 30 valid frames per hand.
   Consistency across each side's samples is checked before saving. `S` saves
   after both sides have enough samples; scanning both left and right stores
   independent templates.
   Pressing `E` to add a side keeps the existing template for the other side;
   re-enrolling an existing side replaces only that side's template.
3. The app stores only derived numeric features and anatomical hand-side labels
   in `.securesight/hand_profile.json`. The tracker mirrors frames before
   MediaPipe processing, whose handedness convention expects mirrored input;
   the reported Left/Right labels are kept unchanged. Each hand remains a
   separate 21-landmark collection. Both sides may be sampled simultaneously
   or one at a time. No camera frames or images are saved. The user can
   enroll/re-enroll (`e`), finish with both sides (`s`),
   cancel re-enrollment (`c`), delete the profile (`d`), toggle debug (`x`),
   or exit (`q`/`Esc`).
4. During operation, the tracker detects up to two hands. Candidate matching
   classifies each detection into `confident_match`, `uncertain`, `no_match`,
   `ambiguous` (multiple plausible hands), or `invalid`.
5. Control engages (`PRIVATE_ACTIVE`) only after **three consecutive**
   `confident_match` frames for a single unambiguous hand. While active with one
   detected hand, continuity tracks wrist travel (`<= 1.5x` max palm width) and
   palm scale ratio (`[0.55, 1.85]`). Switching from one enrolled hand side to
   the other triggers three-frame re-verification. If multiple hands appear,
   all
   detections are re-evaluated and any ambiguity suspends control immediately.
6. Whenever control is suspended, cursor smoothing, pinch edge states, and the
   fist-hold timer are reset. Upon resumption, `ClickEdgeDetector.seed_without_click`
   suppresses any already-pinched state until released, preventing stale clicks.

`PRIVATE_MODE_ENABLED` is `True` so Private mode operates as a local
accidental-interference filter. `PRIVATE_MATCH_THRESHOLD` remains `None` in
code; unless an operator generates `.securesight/matching_calibration.json` via
real multi-participant evaluation, `resolve_threshold_policy` computes a
provisional dispersion-bounded threshold in `[0.12, 0.22]` with a `0.04`
uncertain band and displays an explicit unvalidated-filter notice in the UI and
debug overlay.

## Hand feature representation

The signature contains 23 ratios normalized by the 2D distance between
landmarks 5 and 17:

- wrist-to-middle-MCP palm length;
- thumb and four-finger segment lengths;
- adjacent palm-MCP distances;
- wrist-to-MCP distances for the four fingers.

The profile stores vectors from multiple frames; comparison uses the
coordinate-wise median and RMS feature distance. Lower distance means closer
geometry. In-plane rotation and camera scale are normalized by ratios, while
out-of-plane rotation, perspective, occlusion, lighting-driven detector quality,
movement blur, and similar hand proportions remain known limitations.

This is a filter against accidental control, **not biometric identity
verification**. A photo or screen replay of the enrolled hand is an unaddressed
spoofing risk. No liveness detection is implemented.

## Real-user validation workflow

Use `tools/capture_hand_validation.py` and `tools/evaluate_hand_matching.py`
to measure genuine and impostor score distributions, development-selected
thresholds, held-out validation FAR/FRR, cross-split leakage checks, and
limitations:

1. Collect `enrollment`, `development`, and held-out `validation` captures for
   the enrolled user across varied distances, tilts, and lighting conditions.
2. Collect `development` and `validation` captures from at least three other
   participants under varied conditions, keeping participant IDs anonymous and
   keeping captures out of Git.
3. Run `tools/evaluate_hand_matching.py` to inspect score distributions,
   per-impostor FAR, and held-out FAR/FRR. Calibration export requires explicit
   `--write-calibration --confirm-real-data` and refuses datasets with
   cross-split duplicate vectors.

No real multi-participant validation dataset is included in this repository, so
no empirical FAR or FRR is claimed for the default provisional operating mode.

## Internal states and fail-closed behavior

The user selects Public, Private, or Exit. Internal Private-mode states are:

| State | Meaning | Mouse actions |
|---|---|---|
| `LOCKED` | Startup, explicit exit, unrecovered 5s camera failure, or fatal mouse error | Prohibited |
| `PUBLIC_ACTIVE` | Original `Mouse.py` process is running | Original behavior |
| `PRIVATE_ENROLLING` | Capturing quality-filtered feature-only samples | Prohibited |
| `PRIVATE_VERIFYING` | Initial or resumed 3-frame hand match in progress | Prohibited |
| `PRIVATE_ACTIVE` | Unique enrolled hand verified and continuity clear | Allowed only while gate remains valid |
| `INPUT_SUSPENDED` | Hand missing, uncertain, non-match, ambiguous, or stale frame | Prohibited |

The controller uses monotonic time for deadlines:

| Condition | Behavior |
|---|---|
| Frame gap `> 0.25s` | Suspend immediately; reset gate and gesture state; require 3-frame re-verification |
| Hand missing / non-match / uncertain / ambiguous | Suspend immediately; reset gesture state on suspension and after `1.5s` absence; require 3-frame re-verification |
| Camera read failure | Keep polling `q`/`Esc`, attempt bounded reopen (`1/s`), fail and exit non-zero after `5.0s` |
| Mouse execution failure | Surface error, disable all later mouse actions, clean up, exit non-zero |

## Data handling

- The profile contains numeric geometry vectors and the handedness side only.
- The application and capture utility never retain webcam images.
- The file inherits access permissions from the local Windows user profile;
  the contents are not encrypted and should be treated as sensitive local data.
- `.securesight/` and `fixtures/hand_validation*.jsonl` are Git-ignored.
- Re-enrollment replaces the local profile (`c` cancels back to the prior
  profile if still enrolling); `d` deletes it.

## Current validation status

Automated unit tests use synthetic landmarks and mocks. They verify feature
normalization, profile persistence, corrupted-profile handling, quality checks,
5-state match classification, multi-hand ambiguity, suspension, gesture/pinch
reset, 3-frame recovery, mouse blocking, camera failures, and launcher routing.
Real webcam and multi-participant FAR/FRR validation are separate from unit tests.
