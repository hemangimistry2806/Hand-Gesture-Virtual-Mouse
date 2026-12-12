"""Interactively record one frame of per-hand landmarks to JSONL fixtures."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path


LABEL_KEYS = {
    ord("1"): "open_palm",
    ord("2"): "fist",
    ord("3"): "pinch_left",
    ord("4"): "pinch_right",
    ord("5"): "point",
}


def main() -> int:
    import cv2

    from controller.camera import Camera, CameraFailure
    from controller.hand_tracker import HandTracker

    fixture_dir = Path(__file__).resolve().parents[1] / "fixtures"
    label = "open_palm"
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
                    "Label: {} | 1-5 select | S save | Q quit".format(label),
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow("SecureSight Landmark Fixture Recorder", preview)
            else:
                current_hands = []
                current_timestamp = None

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return 0
            if key in LABEL_KEYS:
                label = LABEL_KEYS[key]
            elif key == ord("s") and current_hands:
                fixture_dir.mkdir(parents=True, exist_ok=True)
                record = {
                    "label": label,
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
