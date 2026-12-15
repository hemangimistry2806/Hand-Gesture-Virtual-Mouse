"""Interactively record one frame of per-hand landmarks to JSONL fixtures."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
repository_root_string = str(REPOSITORY_ROOT)
if repository_root_string not in sys.path:
    sys.path.insert(0, repository_root_string)


def _unique_key_map(entries):
    mapping = {}
    for key, value in entries:
        if key in mapping:
            raise ValueError("duplicate recorder key: {!r}".format(chr(key)))
        mapping[key] = value
    return mapping


LABEL_KEYS = _unique_key_map(
    (
        (ord("1"), "open_palm"),
        (ord("2"), "fist"),
        (ord("3"), "relaxed"),
        (ord("4"), "partial"),
        (ord("5"), "pinch_left"),
        (ord("6"), "pinch_right"),
    )
)
ORIENTATION_KEYS = _unique_key_map(
    (
        (ord("u"), "upright"),
        (ord("t"), "tilted"),
        (ord("d"), "down"),
        (ord("s"), "sideways"),
    )
)
DISTANCE_KEYS = _unique_key_map(
    (
        (ord("n"), "near"),
        (ord("f"), "far"),
    )
)


def main() -> int:
    import cv2

    from controller.camera import Camera, CameraFailure
    from controller.hand_tracker import HandTracker

    fixture_dir = REPOSITORY_ROOT / "fixtures"
    label = None
    orientation = None
    distance = None
    camera = Camera(cv2_module=cv2)
    tracker = None
    current_hands = []
    current_timestamp = None

    try:
        tracker = HandTracker(cv2_module=cv2)
        while True:
            try:
                success, frame = camera.read()
            except CameraFailure as exc:
                print(str(exc), file=sys.stderr)
                return 1

            if success and frame is not None:
                preview, current_hands = tracker.process_with_frame(frame)
                current_timestamp = datetime.now(timezone.utc).isoformat()
                cv2.putText(
                    preview,
                    "Gesture: {} | Orientation: {} | Distance: {}".format(
                        label or "NOT SET",
                        orientation or "NOT SET",
                        distance or "NOT SET",
                    ),
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )
                cv2.putText(
                    preview,
                    "Gesture 1-6 | Orientation U/T/D/S | Distance N/F | W save | Q quit",
                    (12, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow("SecureSight Landmark Fixture Recorder", preview)
            else:
                current_hands = []
                current_timestamp = None

            key = cv2.waitKey(1) & 0xFF
            if ord("A") <= key <= ord("Z"):
                key += ord("a") - ord("A")
            if key == ord("q"):
                return 0
            if key in LABEL_KEYS:
                label = LABEL_KEYS[key]
            elif key in ORIENTATION_KEYS:
                orientation = ORIENTATION_KEYS[key]
            elif key in DISTANCE_KEYS:
                distance = DISTANCE_KEYS[key]
            elif key == ord("w"):
                if not all((label, orientation, distance)):
                    print(
                        "Select a gesture, orientation, and distance before saving.",
                        file=sys.stderr,
                    )
                    continue
                if not current_hands or current_timestamp is None:
                    print("No current-frame landmarks to save.", file=sys.stderr)
                    continue
                fixture_dir.mkdir(parents=True, exist_ok=True)
                record = {
                    "label": label,
                    "orientation": orientation,
                    "distance": distance,
                    "timestamp": current_timestamp,
                    "hands": current_hands,
                }
                path = fixture_dir / "{}.jsonl".format(label)
                with path.open("a", encoding="utf-8") as fixture_file:
                    fixture_file.write(json.dumps(record, separators=(",", ":")) + "\n")
                print("Saved {} hand(s) to {}".format(len(current_hands), path))
    finally:
        if tracker is not None:
            tracker.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
