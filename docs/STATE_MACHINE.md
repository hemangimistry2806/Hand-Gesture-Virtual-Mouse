# SecureSight Local Modes and Private Hand Control

Status: current product design; Python-only, single-user, locally deployed.

## Product boundary

SecureSight offers two user-facing modes: **Public** and **Private**. It does
not use WebAuthn, passkeys, Node.js, Express, SQLite, HMAC leases, IPC, cloud
services, face recognition, or a multi-user account service. The internal
fixture and validation tools are development tools, not application screens.

Public mode launches `Mouse.py` as a separate Python process and retains its
original gesture and mapping behavior. A targeted cursor filter and removal of
PyAutoGUI's 100 ms per-call delay were approved to address observed jitter and
lag: a three-sample median on mapped cursor targets, a 5-pixel deadband, and
1/3 easing. Both modes now set PyAutoGUI's extra call pause to zero. Pinch
clicks are edge-triggered and use provisional thresholds relative to palm
width. Private mode uses the Python camera, tracker, gesture calculations, and
mouse executor so a hand-selection gate can suspend actions when matching is
uncertain.

## User flows

### Public

1. The launcher asks the user to choose Public or Private.
2. Public starts the repository's original `Mouse.py` with the current Python
   interpreter and repository root as its working directory.
3. The original preview, gestures, exits, and mouse behavior remain in effect.

### Private

1. The user scans one hand in the camera guide. Enrollment collects at least
   30 valid landmark frames, sampled across the scan while the user slowly
   rotates the hand and changes distance.
2. The app stores only derived numeric features and the MediaPipe left/right
   side label in `.securesight/hand_profile.json`. It never writes camera
   frames or images. The user can re-enroll or delete the profile in Private
   mode.
3. During operation, the tracker can detect up to two hands. Handedness and its
   confidence are a cheap side filter, not identity evidence. Geometry verifies
   the selected hand at engagement and after continuity loss or low confidence.
4. The controller follows that hand by continuity while its track remains
   unambiguous. It suspends movement and clicks when the hand is missing,
   ambiguous, too small, or not confidently matched. It resumes only after
   three consecutive valid match frames.

The current continuity implementation uses wrist-center travel bounded by 1.5
times the larger of the previous/current palm widths per frame. This is an
initial engineering bound, not a measured identity criterion; validate its
false switches and false suspensions on real camera sequences before enabling
Private control.

Private mouse control is currently **disabled**. `PRIVATE_MODE_ENABLED` is
false and no match threshold is configured. Enrollment and scoring code are
available for controlled evaluation, but synthetic tests do not enable control.

## Hand feature representation

The experimental signature contains 23 ratios normalized by the 2D distance
between landmarks 5 and 17:

- wrist-to-middle-MCP palm length;
- thumb and four-finger segment lengths;
- adjacent palm-MCP distances;
- wrist-to-MCP distances for the four fingers.

The profile stores vectors from multiple frames; comparison uses the
coordinate-wise median and RMS feature distance. Lower distance means closer
geometry. No universal cutoff is assumed. In-plane rotation and camera scale
are partly handled by ratios, while out-of-plane rotation, perspective,
occlusion, lighting-driven detector quality, movement blur, and similar hand
proportions can change or collide in 2D landmark space.

This is a filter against accidental control, **not biometric identity
verification**. A photo or screen replay of the enrolled hand is an unaddressed
spoofing risk. No liveness detection is implemented.

## Required real-user validation

Private mouse control must remain disabled until all of the following are
completed and reviewed:

1. Collect enrollment frames for one person, then separate development and
   held-out validation frames from that person in later captures.
2. Collect development and validation frames from at least three other people.
3. Include varied hand orientations, camera distances, lighting, and ordinary
   movement. Keep participant IDs anonymous and keep the feature-only dataset
   out of Git.
4. Use `tools/evaluate_hand_matching.py` to report genuine and impostor score
   distributions, choose a candidate threshold using development data only,
   and measure false-accept and false-reject rates on held-out validation data.
5. Review the results and limitations before setting an application threshold
   or enabling Private mouse actions. The evaluator never approves control
   automatically.

No real-user capture set is currently present, so SecureSight has no measured
false-accept or false-reject rate. Do not describe the matcher as validated.

## Internal states and fail-closed behavior

The user still selects only Public or Private. Internal states are:

| State | Meaning | Mouse actions |
|---|---|---|
| `LOCKED` | Startup, explicit exit, unrecovered camera failure, or fatal mouse error | Prohibited |
| `PUBLIC_ACTIVE` | Original `Mouse.py` process is running | Original behavior |
| `PRIVATE_ENROLLING` | Capturing feature-only enrollment samples | Prohibited |
| `PRIVATE_VERIFYING` | Initial or resumed hand comparison is in progress | Prohibited |
| `PRIVATE_ACTIVE` | The unique enrolled hand has verified and continuity remains clear | Allowed only while the gate remains valid |
| `INPUT_SUSPENDED` | Required hand/frame is missing, stale, ambiguous, or uncertain | Prohibited |

The Python controller uses monotonic time for deadlines. Preserve these accepted
recovery bounds unless separately reviewed:

| Condition | Behavior |
|---|---|
| No fresh frame | Suspend immediately; lock/exit after 2 seconds |
| Required hand missing in fresh frames | Suspend immediately; lock/exit after 1.5 seconds |
| Private recovery | Three consecutive valid matches before actions resume |
| Camera read failure | Keep polling `q`/Esc, attempt bounded reopen, fail after 5 seconds |
| Mouse execution failure | Surface error, prohibit all later mouse actions, clean up, exit non-zero |

The 1.5-second hand-loss and 2-second no-frame timers have separate ownership.
Neither can be extended by a grace period. Resume never happens automatically
from an uncertain match; the required verification frames must pass.

The proposed emergency-stop hotkey is not implemented and remains undecided.
Avoid F12 because Windows or another application may reserve it. The existing
`q` and fist exits are application exits, not proof of hand identity.

## Data handling

- The profile contains numeric geometry vectors and the handedness side only.
- The application and capture utility do not retain webcam images.
- The file inherits access permissions from the local Windows user profile;
  the contents are not encrypted and should be treated as sensitive local data.
- `.securesight/` and `fixtures/hand_validation*.jsonl` are Git-ignored.
- The validation dataset includes anonymous participant IDs and derived
  features; delete it after evaluation if it is no longer needed.
- Re-enrollment replaces the local profile; the Private UI can delete it.

## Current validation status

Automated unit tests use synthetic landmark vectors and mocks. They verify
feature normalization, profile storage, threshold arithmetic, hand-side
filtering, continuity, suspension, and recovery. They do not demonstrate
real-world identity accuracy or hardware operation. Real webcam, display, and
mouse checks are tracked separately from those tests.
