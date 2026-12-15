"""Mock-only camera tests; no camera or display is opened."""

from types import SimpleNamespace

import pytest

from controller.camera import Camera, CameraFailure


class FakeClock:
    def __init__(self, value=0.0):
        self.value = value

    def __call__(self):
        return self.value


class FakeCapture:
    def __init__(self, reads=(), opened=True):
        self.reads = list(reads)
        self.opened = opened
        self.settings = []
        self.read_count = 0
        self.released = False

    def set(self, property_id, value):
        self.settings.append((property_id, value))

    def read(self):
        self.read_count += 1
        if self.reads:
            return self.reads.pop(0)
        return False, None

    def isOpened(self):
        return self.opened

    def release(self):
        self.released = True


class FakeCV2:
    def __init__(self, captures):
        self.captures = list(captures)
        self.opened_indices = []

    def VideoCapture(self, index):
        self.opened_indices.append(index)
        return self.captures.pop(0)


def test_camera_sets_baseline_resolution_and_returns_frames():
    frame = object()
    capture = FakeCapture([(True, frame)])
    cv2 = FakeCV2([capture])
    camera = Camera(cv2_module=cv2, clock=FakeClock())

    assert capture.settings == [(3, 640), (4, 480)]
    assert camera.read() == (True, frame)
    camera.release()
    assert capture.released is True


def test_failed_read_returns_immediately_then_raises_at_five_seconds():
    clock = FakeClock()
    capture = FakeCapture([(False, None), (False, None), (False, None)])
    camera = Camera(cv2_module=FakeCV2([capture]), clock=clock)

    assert camera.read() == (False, None)
    assert capture.read_count == 1
    clock.value = 4.99
    assert camera.read() == (False, None)
    assert capture.read_count == 2
    clock.value = 5.0
    with pytest.raises(CameraFailure, match="continuously for 5.0 seconds"):
        camera.read()
    assert capture.released is True


def test_explicit_reopen_does_not_reset_continuous_failure_timer():
    clock = FakeClock()
    first = FakeCapture([(False, None)])
    second = FakeCapture(opened=False)
    cv2 = FakeCV2([first, second])
    camera = Camera(cv2_module=cv2, clock=clock)

    assert camera.read() == (False, None)
    clock.value = 3.0
    assert camera.reopen() is False
    assert first.released is True
    clock.value = 5.0
    with pytest.raises(CameraFailure):
        camera.reopen()
    assert second.released is True


def test_successful_read_clears_failure_timer():
    clock = FakeClock()
    capture = FakeCapture([(False, None), (True, "recovered"), (False, None)])
    camera = Camera(cv2_module=FakeCV2([capture]), clock=clock)

    assert camera.read() == (False, None)
    clock.value = 4.0
    assert camera.read() == (True, "recovered")
    clock.value = 9.0
    assert camera.read() == (False, None)


def test_read_after_timeout_raises_before_another_capture_attempt():
    clock = FakeClock()
    capture = FakeCapture([(False, None), (True, "late recovery")])
    camera = Camera(cv2_module=FakeCV2([capture]), clock=clock)
    assert camera.read() == (False, None)
    clock.value = 5.0

    with pytest.raises(CameraFailure):
        camera.read()
    assert capture.read_count == 1
    assert capture.released is True
