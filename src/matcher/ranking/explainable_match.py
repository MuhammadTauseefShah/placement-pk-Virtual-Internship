"""
Deterministic, explainable skill-match scorer — Week 3, Task 2.

Rule:
  score = round(
      req_ratio * 75.0
    + pref_ratio * 25.0,
    1,
  )

where each ratio is the fraction of normalized required/preferred skills
matched by the candidate. Empty required or preferred lists count as 1.0
so an empty list never causes a ZeroDivisionError.
"""

from __future__ import annotations

from typing import Any, Iterable


def _normalize_skills(skills: Iterable[Any] | None) -> set[str]:
    """Normalize skills with str(s).strip().lower(), drop empties, dedupe."""
    if not skills:
        return set()
    if isinstance(skills, str):
        skills = [skills]

    normalized: set[str] = set()
    for skill in skills:
        cleaned = str(skill).strip().lower()
        if cleaned:
            normalized.add(cleaned)
    return normalized


def compute_explainable_match(
    candidate_skills: Iterable[Any] | None,
    required_skills: Iterable[Any] | None,
    preferred_skills: Iterable[Any] | None,
) -> dict[str, Any]:
    """Compute a 0-100 skill-match score with an explanation.

    Returns:
        {
            "score": float rounded to 1 decimal,
            "matched_required": sorted list of matched required skills,
            "missing_required": sorted list of missing required skills,
        }
    """
    candidate = _normalize_skills(candidate_skills)
    required = _normalize_skills(required_skills)
    preferred = _normalize_skills(preferred_skills)

    matched_required_set = candidate & required
    missing_required_set = required - candidate

    req_ratio = len(matched_required_set) / len(required) if required else 1.0
    pref_ratio = len(candidate & preferred) / len(preferred) if preferred else 1.0

    score = round((req_ratio * 75.0) + (pref_ratio * 25.0), 1)

    return {
        "score": score,
        "matched_required": sorted(matched_required_set),
        "missing_required": sorted(missing_required_set),
    }


__all__ = ["compute_explainable_match"]
