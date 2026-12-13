"""Evaluate genuine/impostor scores from internal feature-only JSONL capture."""

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controller.hand_identity import create_profile_from_features, match_score_features


def _rates(genuine_scores, impostor_scores, threshold):
    false_reject = sum(score > threshold for score in genuine_scores) / len(genuine_scores)
    false_accept = sum(score <= threshold for score in impostor_scores) / len(impostor_scores)
    return false_accept, false_reject


def _summary(scores):
    finite_scores = [score for score in scores if math.isfinite(score)]
    if not finite_scores:
        return {
            "count": len(scores),
            "geometric_score_count": 0,
            "rejected_by_handedness": len(scores),
            "min": None,
            "median": None,
            "max": None,
        }
    return {
        "count": len(scores),
        "geometric_score_count": len(finite_scores),
        "rejected_by_handedness": len(scores) - len(finite_scores),
        "min": min(finite_scores),
        "median": statistics.median(finite_scores),
        "max": max(finite_scores),
    }


def evaluate_records(records, enrolled_subject):
    enrollment = [
        row for row in records
        if row["subject_id"] == enrolled_subject and row["split"] == "enrollment"
    ]
    if not enrollment:
        raise ValueError("no enrollment samples for the enrolled subject")
    sides = {row["handedness"] for row in enrollment}
    if len(sides) != 1:
        raise ValueError("enrollment samples have inconsistent handedness")
    profile = create_profile_from_features(
        [row["features"] for row in enrollment], sides.pop()
    )

    scores = {
        split: {"genuine": [], "impostor": defaultdict(list)}
        for split in ("development", "validation")
    }
    for row in records:
        if row["split"] not in scores:
            continue
        score = (
            match_score_features(profile, row["features"])
            if row["handedness"] == profile["handedness"]
            else math.inf
        )
        if row["subject_id"] == enrolled_subject:
            scores[row["split"]]["genuine"].append(score)
        else:
            scores[row["split"]]["impostor"][row["subject_id"]].append(score)

    development = scores["development"]
    validation = scores["validation"]
    if not development["genuine"] or not validation["genuine"]:
        raise ValueError("genuine development and validation samples are required")
    if len(development["impostor"]) < 3 or len(validation["impostor"]) < 3:
        raise ValueError("at least three impostor people are required in each split")
    dev_impostors = [score for group in development["impostor"].values() for score in group]
    val_impostors = [score for group in validation["impostor"].values() for score in group]
    candidates = sorted(
        score
        for score in set(development["genuine"] + dev_impostors)
        if math.isfinite(score)
    )
    if not candidates:
        raise ValueError("no finite development scores are available")
    thresholds = [0.0]
    thresholds.extend((a + b) / 2.0 for a, b in zip(candidates, candidates[1:]))
    thresholds.append(candidates[-1])
    chosen = min(
        thresholds,
        key=lambda value: (
            sum(_rates(development["genuine"], dev_impostors, value)) / 2.0,
            _rates(development["genuine"], dev_impostors, value)[0],
        ),
    )
    validation_far, validation_frr = _rates(validation["genuine"], val_impostors, chosen)
    return {
        "enrolled_subject": enrolled_subject,
        "enrollment_samples": len(enrollment),
        "development_genuine": _summary(development["genuine"]),
        "development_impostor": _summary(dev_impostors),
        "validation_genuine": _summary(validation["genuine"]),
        "validation_impostor": _summary(val_impostors),
        "development_threshold_candidate": chosen,
        "validation_false_accept_rate": validation_far,
        "validation_false_reject_rate": validation_frr,
        "validation_impostor_people": len(validation["impostor"]),
        "approved_for_private_control": False,
        "note": "Candidate only; requires human review and broader real-user validation.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="feature-only JSONL from capture_hand_validation.py")
    parser.add_argument("--enrolled-subject", required=True)
    arguments = parser.parse_args()
    with open(arguments.dataset, "r", encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]
    try:
        report = evaluate_records(records, arguments.enrolled_subject)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
