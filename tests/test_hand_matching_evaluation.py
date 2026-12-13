"""Synthetic tests exercise the evaluator only, not real hand accuracy."""

import pytest

from controller.hand_identity import FEATURE_COUNT, extract_features
from tools.evaluate_hand_matching import evaluate_records


def synthetic_hand(offset=0.0):
    return [[landmark_id, 100 + landmark_id * 5 + offset,
             120 + landmark_id * 3 + offset]
            for landmark_id in range(21)]


def row(subject, split, features):
    return {
        "subject_id": subject,
        "split": split,
        "handedness": "Right",
        "features": list(features),
    }


def test_evaluator_reports_separate_held_out_far_and_frr_without_approving():
    owner = extract_features(synthetic_hand())
    records = [row("owner", "enrollment", owner) for _ in range(30)]
    for split in ("development", "validation"):
        records.append(row("owner", split, owner))
        for index in range(3):
            impostor = [value + 0.3 + index * 0.1 for value in owner]
            records.append(row("person-{}".format(index), split, impostor))
    report = evaluate_records(records, "owner")
    assert report["validation_false_accept_rate"] == 0.0
    assert report["validation_false_reject_rate"] == 0.0
    assert report["validation_impostor_people"] == 3
    assert report["approved_for_private_control"] is False


def test_evaluator_requires_three_impostor_people_per_split():
    vector = [0.1] * FEATURE_COUNT
    records = [row("owner", "enrollment", vector) for _ in range(30)]
    records.extend(row("owner", split, vector) for split in ("development", "validation"))
    with pytest.raises(ValueError, match="three impostor"):
        evaluate_records(records, "owner")
