"""Literal NumPy baseline versus pure-engine mapping and smoothing trajectories."""

import importlib.util
from pathlib import Path

import numpy as np

from controller.gesture_engine import SmoothingState, map_to_screen


_REFERENCE_PATH = Path(__file__).with_name("reference_baseline.py")
_REFERENCE_SPEC = importlib.util.spec_from_file_location(
    "secure_sight_mapping_reference", _REFERENCE_PATH
)
reference = importlib.util.module_from_spec(_REFERENCE_SPEC)
_REFERENCE_SPEC.loader.exec_module(reference)


def test_every_integer_camera_x_maps_to_numpy_float():
    for x in range(641):
        mapped_x, _ = map_to_screen(x, 240, 1920, 1080)
        expected = float(np.interp(x, (100, 540), (0, 1920)))
        assert mapped_x == expected


def test_every_integer_camera_y_maps_to_numpy_float():
    for y in range(481):
        _, mapped_y = map_to_screen(320, y, 1920, 1080)
        expected = float(np.interp(y, (100, 380), (0, 1080)))
        assert mapped_y == expected


def test_multi_frame_numpy_pipeline_matches_engine_with_jitter_and_clamping():
    control_samples = [
        (320, 240),
        (321, 240),  # jitter suppression
        (323, 243),
        (700, 500),  # clamp at upper edges
        (700, 500),
        (-40, -25),  # clamp at lower edges
        (101, 101),
        (640, 480),
    ]
    smoother = SmoothingState()
    baseline_previous = None

    for control_x, control_y in control_samples:
        baseline_target = (
            float(np.interp(control_x, (100, 540), (0, 1920))),
            float(np.interp(control_y, (100, 380), (0, 1080))),
        )
        assert map_to_screen(control_x, control_y, 1920, 1080) == baseline_target
        engine_output = smoother.update(*map_to_screen(control_x, control_y, 1920, 1080))

        if baseline_previous is None:
            # B9: seed and emit first mapped point directly.
            baseline_previous = baseline_target
            baseline_output = (int(baseline_target[0]), int(baseline_target[1]))
        else:
            baseline_output, baseline_previous = reference.original_smoothing_step(
                baseline_previous[0],
                baseline_previous[1],
                baseline_target[0],
                baseline_target[1],
            )

        assert engine_output == baseline_output
        assert smoother.previous == baseline_previous
