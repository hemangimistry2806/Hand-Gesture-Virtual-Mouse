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

In both modes, cursor movement follows the index fingertip; thumb-index and
thumb-middle pinches continue to control left and right clicks.

- **Public mode** starts the repository's current `Mouse.py` as a subprocess.
- **Private mode** opens the webcam preview and begins enrollment if no valid
  profile exists (missing or corrupted profiles trigger enrollment cleanly):
  - Enroll both anatomical hands once: show both open hands in the guide, or
    present them one at a time. The preview identifies each MediaPipe side.
    SecureSight collects 30 quality-checked samples for each side and saves
    automatically when both are ready; `s` can finish once both sides have
    enough samples. When adding a hand with `e`, the existing side is kept and
    only the scanned side is added or replaced. The cursor stays inactive while
    enrolling. Only numeric features and hand-side labels are stored; no camera
    images are saved.
  - Once enrolled, 3 consecutive confident matches activate Private mouse control.
  - Either enrolled hand can control the cursor after enrollment; switching
    hands briefly re-verifies the new side. Use one hand at a time while
    controlling. If both enrolled hands appear equally plausible, control
    suspends safely.
  - Missing hand, uncertain match, multiple ambiguous hands, low tracking
    confidence, or frame gaps immediately suspend mouse actions, reset gesture
    state, and require 3 consecutive valid matches before control resumes (with
    stale pinches suppressed on re-entry).
  - Keys in Private mode: `e` enroll/re-enroll, `c` cancel re-enrollment (when a
    prior profile exists), `s` finish enrollment after both sides are ready,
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
