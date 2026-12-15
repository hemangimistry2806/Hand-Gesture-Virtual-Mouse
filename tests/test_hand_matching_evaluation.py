"""Synthetic tests exercise the evaluator only, not real hand accuracy."""

import pytest

from controller.hand_identity import FEATURE_COUNT, extract_features
from tools.evaluate_hand_matching import evaluate_records


def synthetic_hand(offset=0.0):
    return [[landmark_id, 100 + landmark_id * 5 + offset,
             120 + landmark_id * 3 + offset]
            for landmark_id in range(21)]


def row(subject, split, features, handedness="Right"):
    return {
        "subject_id": subject,
        "split": split,
        "handedness": handedness,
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


def test_evaluator_handles_separate_enrolled_templates_for_both_hands():
    right = extract_features(synthetic_hand())
    left = tuple(value + (0.02 if index == 0 else 0.0) for index, value in enumerate(right))
    records = [row("owner", "enrollment", right, "Right") for _ in range(30)]
    records.extend(row("owner", "enrollment", left, "Left") for _ in range(30))
    for split in ("development", "validation"):
        records.append(row("owner", split, right, "Right"))
        records.append(row("owner", split, left, "Left"))
        for index in range(3):
            impostor = [value + 0.3 + index * 0.1 for value in right]
            records.append(row("person-{}".format(index), split, impostor, "Right"))
    report = evaluate_records(records, "owner")
    assert set(report["enrolled_handednesses"]) == {"Left", "Right"}
    assert report["validation_false_accept_rate"] == 0.0
    assert report["validation_false_reject_rate"] == 0.0


def test_threshold_selector_does_not_silently_ignore_impossible_far_limit():
    from tools.evaluate_hand_matching import _select_threshold

    with pytest.raises(ValueError, match="no development threshold"):
        _select_threshold([0.0, 0.0], [0.0, 0.0], max_dev_far=0.0)
    with pytest.raises(ValueError, match="max_dev_far"):
        _select_threshold([0.0], [1.0], max_dev_far=1.1)


def test_evaluator_reports_score_distributions_limitations_and_leakage(tmp_path):
    import json
    from tools.evaluate_hand_matching import main as eval_main

    owner = extract_features(synthetic_hand())
    records = [row("owner", "enrollment", owner) for _ in range(30)]
    for split in ("development", "validation"):
        # Distinct genuine perturbation across dev and val
        delta = 0.01 if split == "development" else 0.02
        records.append(row("owner", split, [v + delta for v in owner]))
        for index in range(3):
            impostor = [value + 0.3 + index * 0.1 + delta for value in owner]
            records.append(row("person-{}".format(index), split, impostor))

    report = evaluate_records(records, "owner")
    assert report["cross_split_duplicate_vectors"] == 0
    assert report["validation_genuine"]["p90"] is not None
    assert report["validation_impostor"]["p10"] is not None
    assert len(report["validation_impostor_by_subject"]) == 3
    assert any("biometric" in note.lower() for note in report["limitations"])

    dataset = tmp_path / "val.jsonl"
    dataset.write_text(
        "\n".join(json.dumps(item) for item in records) + "\n", encoding="utf-8"
    )
    cal_file = tmp_path / "cal.json"

    # Without --confirm-real-data, calibration export is refused
    with pytest.raises(SystemExit):
        eval_main([str(dataset), "--enrolled-subject", "owner", "--write-calibration", str(cal_file)])
    assert not cal_file.exists()

    # With --confirm-real-data and no leakage, calibration file is written safely
    assert (
        eval_main(
            [
                str(dataset),
                "--enrolled-subject",
                "owner",
                "--write-calibration",
                str(cal_file),
                "--confirm-real-data",
            ]
        )
        == 0
    )
    saved = json.loads(cal_file.read_text(encoding="utf-8"))
    assert saved["biometric_claim"] is False
    assert saved["approved_for_private_control"] is True
