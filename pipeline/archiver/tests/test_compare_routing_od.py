"""Tests for scripts/compare_routing_od.py recall & arrival regression gates."""

from __future__ import annotations

from scripts.compare_routing_od import evaluate_pair_violations, summarize_response


def test_candidate_recall_regression_flagged() -> None:
    row = {
        "baseline": {
            "count": 10,
            "earliest_arr_min": 600.0,
            "viable_earliest_arr_min": 600.0,
            "canceled_pairs": [],
            "min_transfers": 0,
        },
        "shadow": {
            "count": 5,
            "earliest_arr_min": 600.0,
            "viable_earliest_arr_min": 600.0,
            "canceled_pairs": [],
            "min_transfers": 0,
        },
    }
    violations = evaluate_pair_violations(row, min_candidate_recall=0.75)
    assert any("candidate_recall_regressed" in v for v in violations)
    assert row["candidate_recall"] == 0.5


def test_cancel_recall_regression_flagged() -> None:
    base_payload = {
        "itineraries": [
            {"scheduled_dep_min": 500, "scheduled_arr_min": 620, "arr_min": 620, "is_canceled": True, "transfers": 0},
            {"scheduled_dep_min": 520, "scheduled_arr_min": 640, "arr_min": 640, "is_canceled": False, "transfers": 0},
        ]
    }
    shad_payload = {
        "itineraries": [
            {"scheduled_dep_min": 520, "scheduled_arr_min": 640, "arr_min": 640, "is_canceled": False, "transfers": 0},
        ]
    }
    row = {
        "baseline": summarize_response(base_payload),
        "shadow": summarize_response(shad_payload),
    }
    violations = evaluate_pair_violations(row)
    assert any("cancel_recall" in v for v in violations)
    assert row["cancel_recall"] == 0.0


def test_clean_pair_passes_zero_violations() -> None:
    payload = {
        "itineraries": [
            {"scheduled_dep_min": 500, "scheduled_arr_min": 620, "arr_min": 620, "is_canceled": True, "transfers": 0},
            {"scheduled_dep_min": 510, "scheduled_arr_min": 630, "arr_min": 630, "is_canceled": False, "transfers": 0},
            {"scheduled_dep_min": 530, "scheduled_arr_min": 650, "arr_min": 650, "is_canceled": False, "transfers": 1},
            {"scheduled_dep_min": 550, "scheduled_arr_min": 670, "arr_min": 670, "is_canceled": False, "transfers": 1},
        ]
    }
    row = {
        "baseline": summarize_response(payload),
        "shadow": summarize_response(payload),
    }
    assert evaluate_pair_violations(row) == []
    assert row["candidate_recall"] == 1.0
    assert row["cancel_recall"] == 1.0


def test_min_cancel_recall_threshold_below_100pct_is_honored() -> None:
    base_itins = [
        {"scheduled_dep_min": 500 + i * 5, "scheduled_arr_min": 620 + i * 5, "arr_min": 620 + i * 5, "is_canceled": True, "transfers": 0}
        for i in range(10)
    ]
    shad_itins = base_itins[:9]  # 9/10 = 0.90 recall
    row = {
        "baseline": summarize_response({"itineraries": base_itins}),
        "shadow": summarize_response({"itineraries": shad_itins}),
    }
    assert evaluate_pair_violations(row, min_cancel_recall=0.90) == []
    assert row["cancel_recall"] == 0.9
    violations_strict = evaluate_pair_violations(row, min_cancel_recall=0.95)
    assert any("cancel_recall" in v for v in violations_strict)
