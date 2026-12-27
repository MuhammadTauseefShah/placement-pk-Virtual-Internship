"""Selection-rate fairness audits for synthetic ranking cohorts."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


def evaluate_fairness(
    audit_cohort: Sequence[Mapping[str, Any]],
    *,
    group_key: str = "group",
    score_key: str = "score",
    selection_threshold: float = 50.0,
) -> dict[str, Any]:
    """Evaluate group selection rates using the four-fifths rule.

    Rows are selected when their numeric score is at least
    ``selection_threshold``. If no group has any selected rows, the audit
    fails rather than reporting an uninformative pass.
    """
    if not audit_cohort:
        raise ValueError("audit_cohort must contain at least one row")
    if (
        isinstance(selection_threshold, bool)
        or not isinstance(selection_threshold, (int, float))
        or not math.isfinite(selection_threshold)
    ):
        raise ValueError("selection_threshold must be a finite number")

    selected_counts: dict[str, int] = defaultdict(int)
    group_counts: dict[str, int] = defaultdict(int)

    for index, row in enumerate(audit_cohort):
        if not isinstance(row, Mapping):
            raise TypeError(f"audit_cohort[{index}] must be a mapping")
        group = row.get(group_key)
        if not isinstance(group, str) or not group.strip():
            raise ValueError(f"audit_cohort[{index}].{group_key} must be a non-empty string")

        score = row.get(score_key)
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"audit_cohort[{index}].{score_key} must be numeric")
        if not math.isfinite(score):
            raise ValueError(f"audit_cohort[{index}].{score_key} must be finite")

        group = group.strip()
        group_counts[group] += 1
        if score >= selection_threshold:
            selected_counts[group] += 1

    if len(group_counts) < 2:
        raise ValueError("audit_cohort must contain at least two groups")

    selection_rates = {
        group: selected_counts[group] / count
        for group, count in sorted(group_counts.items())
    }
    highest_rate = max(selection_rates.values())
    lowest_rate = min(selection_rates.values())
    impact_ratio = lowest_rate / highest_rate if highest_rate > 0 else 0.0

    return {
        "passes_four_fifths": highest_rate > 0 and impact_ratio >= 0.8,
        "selection_rates": selection_rates,
        "disparate_impact_ratio": impact_ratio,
        "selection_threshold": selection_threshold,
    }


__all__ = ["evaluate_fairness"]
