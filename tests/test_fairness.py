"""Tests for four-fifths selection-rate fairness audits."""

import pytest

from src.matcher.safety import evaluate_fairness


def test_synthetic_audit_cohort_passes_four_fifths_rule():
    audit_cohort = [
        {"group": group, "score": score}
        for group, scores in {
            "group_a": [88, 82, 76, 69, 61, 59, 54, 52, 49, 30],
            "group_b": [86, 80, 74, 67, 60, 58, 53, 49, 48, 29],
        }.items()
        for score in scores
    ]

    result = evaluate_fairness(audit_cohort, selection_threshold=50)

    assert result["passes_four_fifths"] is True
    assert result["disparate_impact_ratio"] == pytest.approx(0.875)


def test_fairness_audit_fails_when_group_selection_rate_is_below_four_fifths():
    audit_cohort = (
        [{"group": "reference", "score": 80}] * 10
        + [{"group": "comparison", "score": 80}] * 7
        + [{"group": "comparison", "score": 20}] * 3
    )

    result = evaluate_fairness(audit_cohort)

    assert result["passes_four_fifths"] is False
    assert result["disparate_impact_ratio"] == pytest.approx(0.7)


@pytest.mark.parametrize(
    "audit_cohort",
    [
        [],
        [{"group": "only", "score": 80}],
        [{"group": "a", "score": float("nan")}, {"group": "b", "score": 80}],
    ],
)
def test_fairness_audit_rejects_unusable_cohorts(audit_cohort):
    with pytest.raises(ValueError):
        evaluate_fairness(audit_cohort)


@pytest.mark.parametrize("threshold", [None, "50", float("nan"), True])
def test_fairness_audit_rejects_invalid_selection_thresholds(threshold):
    with pytest.raises(ValueError, match="selection_threshold"):
        evaluate_fairness(
            [{"group": "a", "score": 80}, {"group": "b", "score": 75}],
            selection_threshold=threshold,
        )
