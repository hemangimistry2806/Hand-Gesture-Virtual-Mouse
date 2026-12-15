# SecureSight

SecureSight is a locally run, webcam-based virtual mouse with two modes:

- **Public** launches the current branch's `Mouse.py` in a separate Python
  process. Its camera control guide now uses a 30 px margin for a larger active
  area and maps that area across the desktop.
- **Private** can enroll either or both hands from quality-checked webcam
  observations and gates cursor movement and clicks behind a hand-matching
  continuity gate.
  When no multi-participant calibration report exists, Private mode runs with a
  **provisional, unvalidated** threshold bounded by enrollment dispersion and
  displays an explicit unvalidated-filter notice in the preview and debug overlay.

The hand matcher is an accidental-interference filter against another person's
hand unintentionally controlling the cursor. It is **not** biometric identity
verification, does not prove who is holding the hand, and does not defend
against a photo or screen replay.

## Run

Use Python 3.9.13 and install the project dependencies:

```powershell
python -m pip install -r requirements.txt
python -m controller.main
```

Choose `1` (`public`), `2` (`private`), or `q` (`exit`).

- **Public mode** starts the repository's current `Mouse.py` as a subprocess.
- **Private mode** opens the webcam preview and begins enrollment if no valid
  profile exists (missing or corrupted profiles trigger enrollment cleanly):
  - Place one open palm inside the guide; keep it facing the camera and slowly
    vary tilt and distance. The preview identifies whether MediaPipe sees the
    subject's Left or Right hand.
  - Collect 30 quality-checked samples for one hand, then press `s` to finish
    or show the other hand and collect 30 samples for that side. Enrollment
    saves automatically when both sides are ready. When adding a hand with `e`,
    the existing side is kept; a newly scanned side is added, while re-scanning
    an enrolled side replaces that side's template. The cursor stays
    inactive while enrolling. Only numeric features and anatomical hand-side
    labels are stored; no webcam images are saved.
  - Once enrolled, 3 consecutive confident matches activate Private mouse control.
  - Missing hand, uncertain match, multiple ambiguous hands, low tracking
    confidence, or frame gaps immediately suspend mouse actions, reset gesture
    state, and require 3 consecutive valid matches before control resumes (with
    stale pinches suppressed on re-entry).
  - Keys in Private mode: `e` enroll/re-enroll, `c` cancel re-enrollment (when a
    prior profile exists), `s` finish enrollment with the collected hand(s),
    `d` delete saved profile, `x` toggle debug overlay,
    `q` or `Esc` (or 2-second fist hold) exit.

The profile folder and internal validation captures are excluded by
`.gitignore`. The profile is not encrypted; it relies on the local Windows
account's file permissions and should be treated as sensitive data.

## Private-mode validation

Landmark geometry varies with perspective, occlusion, lighting, and detector
quality, and different people can have similar 2D hand proportions. Until real
multi-participant evaluation data is collected, SecureSight has **no measured
FAR or FRR** and marks the Private matcher as provisional/unvalidated.

To collect anonymous feature-only samples and evaluate FAR/FRR:

```powershell
python tools/capture_hand_validation.py --subject-id owner --split enrollment --condition upright_near
python tools/capture_hand_validation.py --subject-id owner --split development --condition varied
python tools/capture_hand_validation.py --subject-id owner --split validation --condition varied
python tools/evaluate_hand_matching.py fixtures/hand_validation.jsonl --enrolled-subject owner
```

Include held-out genuine samples and at least three other people in both
`development` and `validation` splits under varied conditions. After reviewing
the genuine/impostor score distributions, FAR, FRR, and limitations report, an
operator can optionally export a reviewed calibration file:

```powershell
python tools/evaluate_hand_matching.py fixtures/hand_validation.jsonl --enrolled-subject owner --write-calibration --confirm-real-data
```

Never enable or treat synthetic test passes as empirical biometric validation.
Validation captures contain numeric features only; remove them when evaluation
is complete.

## Development checks

```powershell
python -B -m pytest -q -p no:cacheprovider
```

Automated tests use synthetic landmarks and mocks. They verify logic and gating
but do not replace real webcam, display, mouse, or multi-person matching
validation.

`tools/record_fixtures.py` is an internal gesture-fixture recorder. It is not
the application UI.
