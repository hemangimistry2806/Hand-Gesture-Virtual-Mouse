"""Small, lazily loaded OpenCV camera adapter with bounded failure timing."""

import time
from typing import Any, Callable, Optional, Tuple

from . import config


class CameraFailure(RuntimeError):
    """Raised after camera reads have failed continuously for the timeout."""


class Camera:
    """Open a camera, perform single non-waiting reads, and release it.

    ``read`` never sleeps or retries internally. It returns ``(False, None)``
    for a failed read so the caller can continue polling its quit key. A caller
    may make an explicit, single ``reopen`` attempt between reads. Reopen
    failures do not reset the continuous-failure timer; only a successful read
    does. The adapter itself contains no retry loop or delay.
    """

    def __init__(
        self,
        device_index: int = 0,
        cv2_module: Optional[Any] = None,
        clock: Optional[Callable[[], float]] = None,
        failure_timeout_s: float = 5.0,
    ) -> None:
        if cv2_module is None:
            import cv2 as cv2_module

        self._cv2 = cv2_module
        self._clock = clock or time.monotonic
        self._device_index = device_index
        self._failure_timeout_s = float(failure_timeout_s)
        self._failure_started_at: Optional[float] = None
        self._capture: Optional[Any] = None
        self._open_capture()

    def _open_capture(self) -> None:
        capture = self._cv2.VideoCapture(self._device_index)
        capture.set(3, config.CAMERA_WIDTH)
        capture.set(4, config.CAMERA_HEIGHT)
        self._capture = capture

    def _check_failure_timeout(self, now: float) -> None:
        if (
            self._failure_started_at is not None
            and now - self._failure_started_at >= self._failure_timeout_s
        ):
            self.release()
            raise CameraFailure(
                "camera reads failed continuously for {:.1f} seconds".format(
                    self._failure_timeout_s
                )
            )

    def read(self) -> Tuple[bool, Optional[Any]]:
        """Attempt exactly one camera read; return failure immediately."""
        if self._capture is None:
            raise CameraFailure("camera is closed")
        self._check_failure_timeout(self._clock())

        success, frame = self._capture.read()
        now = self._clock()
        if success:
            self._failure_started_at = None
            return True, frame

        if self._failure_started_at is None:
            self._failure_started_at = now
        self._check_failure_timeout(now)
        return False, None

    def reopen(self) -> bool:
        """Make one explicit reopen attempt without extending a failure window."""
        now = self._clock()
        self._check_failure_timeout(now)
        self._release_capture()
        self._open_capture()
        is_opened = getattr(self._capture, "isOpened", None)
        return bool(is_opened()) if callable(is_opened) else True

    def _release_capture(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def release(self) -> None:
        """Release the underlying camera; safe to call repeatedly."""
        self._release_capture()

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()
