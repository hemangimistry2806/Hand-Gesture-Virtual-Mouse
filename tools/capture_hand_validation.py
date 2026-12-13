"""Internal real-user validation capture; writes derived features, never images."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    import cv2

    from controller import config
    from controller.camera import Camera, CameraFailure
    from controller.hand_identity import extract_features
    from controller.hand_tracker import HandTracker

    subject_id = input("Internal participant ID (do not use a real name): ").strip()
    split = input("Split (enrollment/development/validation): ").strip().lower()
    if not subject_id or split not in ("enrollment", "development", "validation"):
        print("Participant ID and valid split are required.", file=sys.stderr)
        return 2

    output_path = ROOT / "fixtures" / "hand_validation.jsonl"
    camera = Camera(cv2_module=cv2)
    tracker = None
    last_reopen_at = None
    try:
        tracker = HandTracker(cv2_module=cv2, max_num_hands=2)
        cv2.namedWindow("SecureSight Validation Capture")
        print("Press S to save a sample; Q or Esc to quit.")
        while True:
            try:
                success, frame = camera.read()
            except CameraFailure as exc:
                print("Camera error: {}".format(exc), file=sys.stderr)
                return 1
            if not success or frame is None:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return 0
                import time
                now = time.monotonic()
                if last_reopen_at is None or now - last_reopen_at >= 1.0:
                    last_reopen_at = now
                    try:
                        camera.reopen()
                    except CameraFailure as exc:
                        print("Camera error: {}".format(exc), file=sys.stderr)
                        return 1
                continue
            last_reopen_at = None
            preview, detections = tracker.process_detections_with_frame(frame)
            cv2.putText(
                preview,
                "Internal validation | {} | {} | hands: {} | S save / Q quit".format(
                    subject_id, split, len(detections)
                ),
                (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1,
            )
            cv2.imshow("SecureSight Validation Capture", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return 0
            if key != ord("s"):
                continue
            if len(detections) != 1:
                print("Save requires exactly one visible hand.", file=sys.stderr)
                continue
            detection = detections[0]
            if (
                detection.handedness not in ("Left", "Right")
                or detection.handedness_score < config.HAND_SIDE_CONFIDENCE_MIN
            ):
                print("Handedness is uncertain; sample was not saved.", file=sys.stderr)
                continue
            try:
                features = extract_features(detection.landmarks)
            except ValueError as exc:
                print("Invalid hand sample: {}".format(exc), file=sys.stderr)
                continue
            output_path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "subject_id": subject_id,
                "split": split,
                "handedness": detection.handedness,
                "features": list(features),
                "captured_utc": datetime.now(timezone.utc).isoformat(),
            }
            with output_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, separators=(",", ":")) + "\n")
            print("Saved derived features only to {}".format(output_path))
    finally:
        try:
            if tracker is not None:
                tracker.close()
        finally:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
