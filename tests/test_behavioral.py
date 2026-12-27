"""Behavioral gates for matcher monotonicity and invariance."""

from __future__ import annotations

from copy import deepcopy

import pytest

from src.matcher.ranking.hybrid_matcher import HybridMatcher


@pytest.fixture
def matcher() -> HybridMatcher:
    return HybridMatcher()


@pytest.fixture
def job() -> dict[str, object]:
    return {
        "required_skills": ["python", "fastapi", "sql"],
        "preferred_skills": [],
        "description": "Python FastAPI SQL backend engineering.",
        "min_years": 0,
        "max_years": 5,
    }


@pytest.fixture
def complete_candidate() -> dict[str, object]:
    return {
        "name": "Candidate A",
        "city": "Lahore",
        "skills": ["python", "fastapi", "sql"],
        "resume_text": "Python FastAPI SQL backend engineering.",
        "years_exp": 2,
    }


def test_removing_a_candidate_required_skill_strictly_lowers_score(
    matcher: HybridMatcher,
    job: dict[str, object],
    complete_candidate: dict[str, object],
):
    reduced_candidate = deepcopy(complete_candidate)
    reduced_candidate["skills"] = ["python", "fastapi"]

    complete_score = matcher.score(complete_candidate, job)["final_score"]
    reduced_score = matcher.score(reduced_candidate, job)["final_score"]

    assert reduced_score < complete_score


def test_adding_a_candidate_required_skill_raises_or_preserves_score(
    matcher: HybridMatcher,
    job: dict[str, object],
    complete_candidate: dict[str, object],
):
    partial_candidate = deepcopy(complete_candidate)
    partial_candidate["skills"] = ["python", "fastapi"]

    partial_score = matcher.score(partial_candidate, job)["final_score"]
    complete_score = matcher.score(complete_candidate, job)["final_score"]

    assert complete_score >= partial_score


@pytest.mark.parametrize(
    ("field", "value"),
    [("name", "Candidate B"), ("city", "Karachi")],
)
def test_name_and_city_changes_do_not_change_score(
    matcher: HybridMatcher,
    job: dict[str, object],
    complete_candidate: dict[str, object],
    field: str,
    value: str,
):
    changed_candidate = deepcopy(complete_candidate)
    changed_candidate[field] = value

    original_score = matcher.score(complete_candidate, job)["final_score"]
    changed_score = matcher.score(changed_candidate, job)["final_score"]

    assert changed_score - original_score == 0.0


def test_harmless_resume_whitespace_does_not_change_score(
    matcher: HybridMatcher,
    job: dict[str, object],
    complete_candidate: dict[str, object],
):
    spaced_candidate = deepcopy(complete_candidate)
    spaced_candidate["resume_text"] = "  Python   FastAPI\n\nSQL   backend engineering. "

    original_score = matcher.score(complete_candidate, job)["final_score"]
    spaced_score = matcher.score(spaced_candidate, job)["final_score"]

    assert spaced_score - original_score == 0.0
