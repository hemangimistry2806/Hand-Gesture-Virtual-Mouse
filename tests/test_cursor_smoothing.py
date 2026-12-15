"""Deterministic tests for Public cursor jitter suppression and easing."""

from controller.cursor_smoothing import CursorSmoother
from controller import config


def test_first_target_seeds_filter_and_stationary_noise_emits_no_move():
    smoother = CursorSmoother()
    assert smoother.update(500.0, 400.0) is None
    for x, y in ((502, 399), (498, 402), (501, 400), (499, 401)):
        assert smoother.update(x, y) is None


def test_large_target_change_is_median_filtered_and_eased_over_frames():
    smoother = CursorSmoother(smoothing=5, jitter_threshold=2)
    assert smoother.update(100.0, 100.0) is None
    first = smoother.update(900.0, 700.0)
    second = smoother.update(900.0, 700.0)
    third = smoother.update(900.0, 700.0)
    assert first is not None and second is not None and third is not None
    assert first[0] < second[0] < third[0] < 900
    assert first[1] < second[1] < third[1] < 700


def test_integer_conversion_happens_only_for_emitted_cursor_position():
    smoother = CursorSmoother(smoothing=7, jitter_threshold=0, sample_window=1)
    assert smoother.update(10.25, 20.75) is None
    output = smoother.update(100.5, 200.5)
    assert output == (23, 46)
    assert smoother.previous == (23.142857142857142, 46.42857142857143)


def test_configured_cursor_filter_responds_with_less_lag():
    smoother = CursorSmoother(
        smoothing=config.PUBLIC_CURSOR_SMOOTHING,
        jitter_threshold=config.PUBLIC_CURSOR_JITTER_THRESHOLD,
        sample_window=config.PUBLIC_CURSOR_MEDIAN_WINDOW,
    )
    assert smoother.update(500.0, 400.0) is None
    moved = smoother.update(900.0, 700.0)
    assert moved is not None
    assert moved[0] > 700
    assert moved[1] > 550
