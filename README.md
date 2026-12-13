# SecureSight

SecureSight is a locally run, webcam-based virtual mouse with two modes:

- **Public** launches `Mouse.py` with the original cursor mapping, a
  three-sample cursor median, 1/3 easing, a 5-pixel deadband, orientation-aware
  fist detection, and non-repeating, palm-scaled pinch clicks.
- **Private** enrolls a hand using the webcam and stores a local, feature-only
  profile. The current build can enroll and evaluate profiles, but Private
  mouse control is deliberately disabled until real-user matching results are
  reviewed.

The hand matcher is an experimental filter against accidental control. It is
not biometric identity verification, does not prove who is holding the hand,
and does not defend against a photo or screen replay.

## Run

Use Python 3.9.13 and install the existing project dependencies:

```powershell
python -m pip install -r requirements.txt
python -m controller.main
```

Choose `1` for Public, `2` for Private, or `q` to quit. Public starts the
repository's `Mouse.py` as a subprocess. Private opens a camera
preview and begins enrollment if no profile exists. During enrollment, place
one open hand in the guide and slowly rotate it and vary its distance. The
preview explicitly indicates that the cursor is inactive during enrollment.
In Public mode, move the hand position around the on-screen guide to move the
cursor; rotating in place is not itself a cursor movement gesture.
At least 30 valid frames are collected. The profile is stored at
`.securesight/hand_profile.json`; no camera images are stored. In Private mode,
`e` re-enrolls, `d` deletes the saved profile, and `q` or Esc exits.

The profile folder and internal validation captures are excluded by
`.gitignore`. The profile is not encrypted; it relies on the local Windows
account's file permissions and should be treated as sensitive data.

## Private-mode validation

Landmark geometry can vary with perspective, occlusion, lighting, and detector
quality. Similar hands can have similar proportions. The enrolled hand is
matched using 23 segment/palm ratios normalized by palm width, with MediaPipe
handedness used only as a side filter. Private mouse control remains disabled
until genuine and impostor scores are measured.

For internal evaluation, collect anonymous samples using:

```powershell
python tools/capture_hand_validation.py
python tools/evaluate_hand_matching.py fixtures/hand_validation.jsonl --enrolled-subject owner
```

Use separate enrollment, development, and validation captures. Include the
enrolled hand and at least three other people in both development and held-out
validation sets. Report the score distributions and false-accept/false-reject
rates. The evaluation tool reports a candidate threshold but never enables
Private control. Review the results before changing that policy. Captures
contain feature numbers only; remove them when evaluation is complete.

## Development checks

```powershell
python -B -m pytest -q -p no:cacheprovider
```

Automated tests use synthetic landmarks and mocks. They do not replace webcam,
display, mouse, or real-person hand-matching validation.

`tools/record_fixtures.py` is an internal gesture-fixture recorder. It is not
the application UI.
