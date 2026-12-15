"""Evaluate genuine/impostor scores from internal feature-only JSONL capture."""

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controller import config
from controller.hand_identity import (
    CALIBRATION_VERSION,
    create_profile_from_hand_features,
    match_score_features,
    profile_handednesses,
    save_calibration,
)


def _rates(
    genuine_scores: Sequence[float],
    impostor_scores: Sequence[float],
    threshold: float,
) -> Tuple[float, float]:
    false_reject = sum(score > threshold for score in genuine_scores) / len(genuine_scores)
    false_accept = sum(score <= threshold for score in impostor_scores) / len(impostor_scores)
    return false_accept, false_reject


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = fraction * (len(sorted_values) - 1)
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return float(sorted_values[low])
    weight = pos - low
    return float(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight)


def _summary(scores: Sequence[float]) -> Dict[str, Any]:
    finite_scores = sorted(score for score in scores if math.isfinite(score))
    if not finite_scores:
        return {
            "count": len(scores),
            "geometric_score_count": 0,
            "rejected_by_handedness": len(scores),
            "min": None,
            "p10": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "max": None,
            "mean": None,
            "stdev": None,
        }
    return {
        "count": len(scores),
        "geometric_score_count": len(finite_scores),
        "rejected_by_handedness": len(scores) - len(finite_scores),
        "min": finite_scores[0],
        "p10": _percentile(finite_scores, 0.10),
        "p25": _percentile(finite_scores, 0.25),
        "median": statistics.median(finite_scores),
        "p75": _percentile(finite_scores, 0.75),
        "p90": _percentile(finite_scores, 0.90),
        "p95": _percentile(finite_scores, 0.95),
        "max": finite_scores[-1],
        "mean": statistics.mean(finite_scores),
        "stdev": statistics.stdev(finite_scores) if len(finite_scores) >= 2 else 0.0,
    }


def _select_threshold(
    genuine_dev: Sequence[float],
    impostor_dev: Sequence[float],
    max_dev_far: Optional[float] = None,
) -> float:
    if max_dev_far is not None and (
        not math.isfinite(float(max_dev_far))
        or not 0.0 <= float(max_dev_far) <= 1.0
    ):
        raise ValueError("max_dev_far must be finite and in [0, 1]")

    candidates = sorted(
        score
        for score in set(list(genuine_dev) + list(impostor_dev))
        if math.isfinite(score)
    )
    if not candidates:
        raise ValueError("no finite development scores are available")
    thresholds = [0.0]
    thresholds.extend((a + b) / 2.0 for a, b in zip(candidates, candidates[1:]))
    thresholds.append(candidates[-1])

    feasible = thresholds
    if max_dev_far is not None:
        filtered = [
            value
            for value in thresholds
            if _rates(genuine_dev, impostor_dev, value)[0] <= max_dev_far
        ]
        if not filtered:
            raise ValueError(
                "no development threshold satisfies max_dev_far={:.4f}".format(
                    max_dev_far
                )
            )
        feasible = filtered

    return min(
        feasible,
        key=lambda value: (
            sum(_rates(genuine_dev, impostor_dev, value)) / 2.0,
            _rates(genuine_dev, impostor_dev, value)[0],
            value,
        ),
    )


def _detect_cross_split_duplicates(records: Sequence[Dict[str, Any]]) -> int:
    train_vectors = set()
    val_vectors = []
    for row in records:
        key = (
            row.get("subject_id"),
            row.get("handedness"),
            tuple(round(float(value), 6) for value in row["features"]),
        )
        if row.get("split") in ("enrollment", "development"):
            train_vectors.add(key)
        elif row.get("split") == "validation":
            val_vectors.append(key)
    return sum(1 for item in val_vectors if item in train_vectors)


def evaluate_records(
    records: Sequence[Dict[str, Any]],
    enrolled_subject: str,
    max_dev_far: Optional[float] = None,
) -> Dict[str, Any]:
    enrollment = [
        row for row in records
        if row["subject_id"] == enrolled_subject and row["split"] == "enrollment"
    ]
    if not enrollment:
        raise ValueError("no enrollment samples for the enrolled subject")
    enrollment_by_side = defaultdict(list)
    for row in enrollment:
        enrollment_by_side[row["handedness"]].append(row["features"])
    profile = create_profile_from_hand_features(enrollment_by_side)
    enrolled_side = profile["handedness"]
    enrolled_sides = profile_handednesses(profile)

    scores: Dict[str, Dict[str, Any]] = {
        split: {"genuine": [], "impostor": defaultdict(list)}
        for split in ("development", "validation")
    }
    conditions = sorted(
        {str(row.get("condition", "standard")) for row in records if row.get("condition")}
    )

    for row in records:
        if row["split"] not in scores:
            continue
        try:
            if row["handedness"] not in enrolled_sides:
                raise ValueError("no enrollment template for this hand side")
            score = match_score_features(
                profile, row["features"], handedness=row["handedness"]
            )
        except ValueError:
            score = math.inf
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

    chosen = _select_threshold(
        development["genuine"], dev_impostors, max_dev_far=max_dev_far
    )
    dev_far, dev_frr = _rates(development["genuine"], dev_impostors, chosen)
    validation_far, validation_frr = _rates(validation["genuine"], val_impostors, chosen)

    val_by_subject = {}
    for subject_id, group_scores in sorted(validation["impostor"].items()):
        finite = [s for s in group_scores if math.isfinite(s)]
        val_by_subject[subject_id] = {
            "count": len(group_scores),
            "false_accept_rate": sum(s <= chosen for s in group_scores) / len(group_scores),
            "median_score": statistics.median(finite) if finite else None,
        }

    cross_split_duplicates = _detect_cross_split_duplicates(records)
    limitations: List[str] = [
        "2D landmark ratios are sensitive to out-of-plane rotation, perspective, and detector jitter.",
        "No liveness or anti-spoofing is implemented against photos or screen replays.",
        "This matcher is an accidental-interference filter only, not biometric identity verification.",
    ]
    if len(validation["genuine"]) < 30:
        limitations.append(
            "Small held-out genuine sample count ({} < 30); FRR estimate has high variance.".format(
                len(validation["genuine"])
            )
        )
    if len(validation["impostor"]) < 5:
        limitations.append(
            "Limited impostor diversity ({} participants); broader multi-person testing is recommended.".format(
                len(validation["impostor"])
            )
        )
    if len(conditions) <= 1:
        limitations.append(
            "Single or untagged recording condition ({}); test varied lighting, distances, and tilts.".format(
                conditions[0] if conditions else "unspecified"
            )
        )
    if cross_split_duplicates > 0:
        limitations.append(
            "Detected {} exact duplicate feature vector(s) shared between train and validation splits (possible data leakage).".format(
                cross_split_duplicates
            )
        )

    return {
        "enrolled_subject": enrolled_subject,
        "enrolled_handedness": enrolled_side,
        "enrolled_handednesses": list(enrolled_sides),
        "enrollment_samples": len(enrollment),
        "conditions_observed": conditions,
        "cross_split_duplicate_vectors": cross_split_duplicates,
        "development_genuine": _summary(development["genuine"]),
        "development_impostor": _summary(dev_impostors),
        "development_false_accept_rate": dev_far,
        "development_false_reject_rate": dev_frr,
        "validation_genuine": _summary(validation["genuine"]),
        "validation_impostor": _summary(val_impostors),
        "validation_impostor_by_subject": val_by_subject,
        "development_threshold_candidate": chosen,
        "validation_false_accept_rate": validation_far,
        "validation_false_reject_rate": validation_frr,
        "validation_impostor_people": len(validation["impostor"]),
        "approved_for_private_control": False,
        "limitations": limitations,
        "note": "Candidate only; requires human review and broader real-user validation.",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="feature-only JSONL from capture_hand_validation.py")
    parser.add_argument("--enrolled-subject", required=True)
    parser.add_argument(
        "--max-dev-far",
        type=float,
        default=None,
        help="Optional upper bound on development FAR when selecting candidate threshold",
    )
    parser.add_argument(
        "--write-calibration",
        nargs="?",
        const=str(config.PRIVATE_CALIBRATION_PATH),
        default=None,
        help="Write reviewed real-data calibration file (requires --confirm-real-data)",
    )
    parser.add_argument(
        "--confirm-real-data",
        action="store_true",
        help="Explicit operator confirmation that dataset contains real multi-participant held-out captures",
    )
    arguments = parser.parse_args(argv)
    with open(arguments.dataset, "r", encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]
    try:
        report = evaluate_records(
            records,
            arguments.enrolled_subject,
            max_dev_far=arguments.max_dev_far,
        )
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    if arguments.write_calibration is not None:
        if not arguments.confirm_real_data:
            parser.error("--write-calibration requires --confirm-real-data after human review")
        if report["cross_split_duplicate_vectors"] > 0:
            parser.error("refusing calibration export due to cross-split duplicate vectors (data leakage)")
        calibration = {
            "schema_version": CALIBRATION_VERSION,
            "biometric_claim": False,
            "approved_for_private_control": True,
            "purpose": "accidental-interference-filter",
            "handedness": (
                report["enrolled_handedness"]
                if len(report["enrolled_handednesses"]) == 1
                else None
            ),
            "threshold": float(report["development_threshold_candidate"]),
            "uncertain_margin": config.PROVISIONAL_UNCERTAIN_MARGIN,
            "validation_false_accept_rate": float(report["validation_false_accept_rate"]),
            "validation_false_reject_rate": float(report["validation_false_reject_rate"]),
            "validation_impostor_people": int(report["validation_impostor_people"]),
            "evaluated_utc": datetime.now(timezone.utc).isoformat(),
            "limitations": report["limitations"],
        }
        save_calibration(calibration, arguments.write_calibration)
        report["calibration_written_to"] = arguments.write_calibration

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
