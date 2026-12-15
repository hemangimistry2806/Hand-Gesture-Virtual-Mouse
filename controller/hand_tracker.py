"""Lazy MediaPipe Hands adapter returning one pixel-landmark list per hand."""

from typing import Any, List, NamedTuple, Optional, Tuple

from . import config

HandLandmarks = List[List[int]]
HandsLandmarks = List[HandLandmarks]


class HandDetection(NamedTuple):
    landmarks: HandLandmarks
    handedness: Optional[str]
    handedness_score: float


class HandTracker:
    """Mirror each frame before MediaPipe and return baseline pixel landmarks."""

    def __init__(
        self,
        mediapipe_module: Optional[Any] = None,
        cv2_module: Optional[Any] = None,
        max_num_hands: Optional[int] = None,
    ) -> None:
        if mediapipe_module is None:
            import mediapipe as mediapipe_module
        if cv2_module is None:
            import cv2 as cv2_module

        self._mp = mediapipe_module
        self._cv2 = cv2_module
        self._hands = self._mp.solutions.hands.Hands(
            max_num_hands=(
                config.MAX_NUM_HANDS if max_num_hands is None else max_num_hands
            ),
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )

    def process(self, frame: Any) -> HandsLandmarks:
        """Return ``[[[id, x, y], ...], ...]``; an empty list means no hands."""
        _, landmarks = self.process_with_frame(frame)
        return landmarks

    def process_with_frame(self, frame: Any) -> Tuple[Any, HandsLandmarks]:
        """Return the mirrored preview frame and per-hand pixel landmarks."""
        preview, detections = self.process_detections_with_frame(frame)
        return preview, [detection.landmarks for detection in detections]

    def process_detections_with_frame(self, frame: Any) -> Tuple[Any, List[HandDetection]]:
        """Return separate 21-point lists and anatomical sides for each hand.

        MediaPipe's handedness convention assumes a mirrored selfie image, so
        mirror before processing and keep its Left/Right labels unchanged.
        """
        mirrored = self._cv2.flip(frame, 1)
        rgb = self._cv2.cvtColor(mirrored, self._cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)
        output: List[HandDetection] = []

        handedness_results = getattr(results, "multi_handedness", None) or []
        for hand_index, hand in enumerate(results.multi_hand_landmarks or []):
            height, width = mirrored.shape[:2]
            one_hand: HandLandmarks = []
            for landmark_id, landmark in enumerate(hand.landmark):
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                one_hand.append([landmark_id, x, y])
            label = None
            score = 0.0
            if hand_index < len(handedness_results):
                classifications = getattr(
                    handedness_results[hand_index], "classification", None
                ) or []
                if classifications:
                    label = getattr(classifications[0], "label", None)
                    score = float(getattr(classifications[0], "score", 0.0))
            output.append(HandDetection(one_hand, label, score))

        return mirrored, output

    def close(self) -> None:
        """Release MediaPipe tracking resources."""
        self._hands.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
