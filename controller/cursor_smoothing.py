"""Small median-plus-smoothing filter for noisy cursor target samples."""

import math
from collections import deque
from statistics import median
from typing import Deque, Optional, Tuple


class CursorSmoother:
    """Suppress short landmark jitter and ease cursor motion toward targets."""

    def __init__(
        self,
        smoothing: float = 7.0,
        jitter_threshold: float = 8.0,
        sample_window: int = 3,
    ) -> None:
        if smoothing <= 0 or sample_window < 1:
            raise ValueError("smoothing must be positive and sample_window at least one")
        self._smoothing = float(smoothing)
        self._jitter_threshold = float(jitter_threshold)
        self._x_samples: Deque[float] = deque(maxlen=sample_window)
        self._y_samples: Deque[float] = deque(maxlen=sample_window)
        self._previous: Optional[Tuple[float, float]] = None
        self.filtered_target: Optional[Tuple[float, float]] = None
        self.movement_distance = 0.0
        self.last_emitted: Optional[Tuple[int, int]] = None

    @property
    def previous(self) -> Optional[Tuple[float, float]]:
        return self._previous

    def update(self, target_x: float, target_y: float) -> Optional[Tuple[int, int]]:
        self._x_samples.append(float(target_x))
        self._y_samples.append(float(target_y))
        target = (median(self._x_samples), median(self._y_samples))
        self.filtered_target = target
        self.last_emitted = None

        if self._previous is None:
            self._previous = target
            return None

        distance = math.hypot(target[0] - self._previous[0], target[1] - self._previous[1])
        self.movement_distance = distance
        if distance <= self._jitter_threshold:
            return None

        current = (
            self._previous[0] + (target[0] - self._previous[0]) / self._smoothing,
            self._previous[1] + (target[1] - self._previous[1]) / self._smoothing,
        )
        self._previous = current
        self.last_emitted = (int(current[0]), int(current[1]))
        return self.last_emitted
