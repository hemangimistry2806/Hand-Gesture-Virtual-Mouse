"""Internal real-user validation capture; writes derived features, never images."""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _prompt_if_missing(value: Optional[str], prompt: str) -> str:
    if value is not None and value.strip():
        return value.strip()
    return input(prompt).strip()


def _parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject-id", help="Anonymous participant ID (never a real name)")
    parser.add_argument(
        "--split",
        choices=("enrollment", "development", "validation"),
        help="Dataset split: enrollment, development, or validation",
    )
    parser.add_argument(
        "--condition",
        default="standard",
        help="Recording condition tag (e.g. upright_near, tilted_far, dim_light)",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "fixtures" / "hand_validation.jsonl"),
        help="Destination JSONL path for derived feature samples",
    )
    parser.add_argument(
        "--burst-count",
        type=int,
        default=10,
        help="Number of spaced frames to capture when pressing B",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    import cv2

    from controller import config
    from controller.camera import Camera, CameraFailure
    from controller.hand_identity import assess_observation
    from controller.hand_tracker import HandTracker

    args = _parse_args(argv)
    subject_id = _prompt_if_missing(
        args.subject_id, "Internal participant ID (do not use a real name): "
    )
    split = _prompt_if_missing(
        args.split, "Split (enrollment/development/validation): "
    ).lower()
    condition = (args.condition or "standard").strip() or "standard"
    if not subject_id or split not in ("enrollment", "development", "validation"):
        print("Participant ID and valid split are required.", file=sys.stderr)
        return 2

    output_path = Path(args.output)
    saved_count = 0
    burst_remaining = 0
    frame_index = 0
    status_note = "Press S to save one sample, B for burst ({}), Q or Esc to quit.".format(
        max(1, args.burst_count)
    )
    print(status_note)

    camera = Camera(cv2_module=cv2)
    tracker = None
    last_reopen_at = None
    try:
        tracker = HandTracker(cv2_module=cv2, max_num_hands=2)
        cv2.namedWindow("SecureSight Validation Capture")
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
            frame_index += 1
            preview, detections = tracker.process_detections_with_frame(frame)

            cv2.putText(
                preview,
                "Validation | {} | {} | {} | saved: {} | hands: {}".format(
                    subject_id, split, condition, saved_count, len(detections)
                ),
                (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
            )
            cv2.putText(
                preview,
                "S save | B burst ({}) | Q/Esc quit".format(max(1, args.burst_count)),
                (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                preview,
                status_note,
                (8, 456),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0) if burst_remaining > 0 else (0, 215, 255),
                1,
            )
            cv2.imshow("SecureSight Validation Capture", preview)
            key = cv2.waitKey(1) & 0xFF
            if ord("A") <= key <= ord("Z"):
                key += ord("a") - ord("A")
            if key in (ord("q"), 27):
                return 0
            if key == ord("b"):
                burst_remaining = max(1, args.burst_count)
                status_note = "Burst capture active: slowly move/tilt hand"
            should_capture = key == ord("s") or (
                burst_remaining > 0 and frame_index % 3 == 0
            )
            if not should_capture:
                continue

            if len(detections) != 1:
                status_note = "Skipped: show exactly one visible hand"
                continue
            detection = detections[0]
            if (
                detection.handedness not in ("Left", "Right")
                or detection.handedness_score < config.HAND_SIDE_CONFIDENCE_MIN
            ):
                status_note = "Skipped: handedness confidence too low"
                continue
            obs = assess_observation(detection.landmarks)
            if not obs.valid or obs.features is None:
                status_note = "Skipped: {}".format(obs.reason)
                continue

            output_path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "subject_id": subject_id,
                "split": split,
                "condition": condition,
                "handedness": detection.handedness,
                "palm_width_px": round(obs.palm_width, 2),
                "palm_aspect": round(obs.palm_aspect, 4),
                "features": list(obs.features),
                "captured_utc": datetime.now(timezone.utc).isoformat(),
            }
            with output_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, separators=(",", ":")) + "\n")
            saved_count += 1
            if burst_remaining > 0:
                burst_remaining -= 1
            status_note = "Saved #{} ({}) to {}".format(
                saved_count, detection.handedness, output_path.name
            )
            print("Saved derived features only (#{}) to {}".format(saved_count, output_path))
    finally:
        try:
            if tracker is not None:
                tracker.close()
        finally:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
