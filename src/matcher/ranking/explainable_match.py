"""
Explainable skill-match calculation — Week 3, Task 2.

Scoring model:
    required skills contribute 75% of the final score
    preferred skills contribute 25% of the final score
    an empty requirement list contributes its full weight (ratio = 1.0)

The result is rounded to one decimal place and includes the sorted matched
and missing required skills for a transparent explanation.
"""

from __future__ import annotations

from typing import Any


def compute_explainable_match(
    candidate_skills: Any,
    required_skills: Any,
    preferred_skills: Any,
) -> dict[str, Any]:
    """Score candidate skills against job requirements and preferences."""

    def clean(values: Any) -> set[str]:
        if values is None:
            return set()
        if isinstance(values, str):
            values = (values,)
        else:
            try:
                iter(values)
            except TypeError:
                values = (values,)

        tokens: set[str] = set()
        for raw in values:
            token = str(raw).strip().lower()
            if token:
                tokens.add(token)
        return tokens

    owned = clean(candidate_skills)
    groups = (
        (clean(required_skills), 75.0),
        (clean(preferred_skills), 25.0),
    )

    matched_required = sorted(groups[0][0] & owned)
    missing_required = sorted(groups[0][0] - owned)

    weighted_parts = []
    for target, weight in groups:
        if not target:
            weighted_parts.append(weight)
        else:
            weighted_parts.append(weight * len(target & owned) / len(target))

    return {
        "score": round(sum(weighted_parts), 1),
        "matched_required": matched_required,
        "missing_required": missing_required,
    }


__all__ = ["compute_explainable_match"]
