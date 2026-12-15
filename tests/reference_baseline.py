"""Frozen calculations copied from the original Mouse.py; never imports it."""

import math
from typing import Optional, Tuple

import numpy as np


def original_thumb_folded(lm_list) -> bool:
    return lm_list[4][1] < lm_list[3][1] or lm_list[4][1] > lm_list[3][1]


def original_is_fist(lm_list) -> bool:
    fingers_down = []
    for tip in (8, 12, 16, 20):
        fingers_down.append(lm_list[tip][2] > lm_list[tip - 2][2])
    thumb_folded = original_thumb_folded(lm_list)
    return all(fingers_down) and thumb_folded


def original_map_float(control_x, control_y, screen_width, screen_height):
    """Keep the original NumPy interpolation results before int() conversion."""
    return (
        float(np.interp(control_x, (100, 540), (0, screen_width))),
        float(np.interp(control_y, (100, 380), (0, screen_height))),
    )


def original_map(control_x, control_y, screen_width, screen_height) -> Tuple[int, int]:
    x, y = original_map_float(control_x, control_y, screen_width, screen_height)
    return int(x), int(y)


def original_smoothing_step(previous_x, previous_y, target_x, target_y):
    distance = math.hypot(target_x - previous_x, target_y - previous_y)
    if distance > 5:
        current_x = previous_x + (target_x - previous_x) / 7
        current_y = previous_y + (target_y - previous_y) / 7
        return (int(current_x), int(current_y)), (current_x, current_y)
    return None, (previous_x, previous_y)


def original_click(left_distance, right_distance) -> Optional[str]:
    if left_distance < 40:
        return "left"
    if right_distance < 40:
        return "right"
    return None


def original_fist_timer_update(
    started_at: Optional[float],
    holding_fist: bool,
    hand_present: bool,
    fist_detected: bool,
    now: float,
):
    """Reproduce original branch behavior, including skipped hand-loss reset."""
    if not hand_present:
        return started_at, holding_fist
    if fist_detected:
        if not holding_fist:
            started_at = now
            holding_fist = True
    else:
        holding_fist = False
    return started_at, holding_fist
