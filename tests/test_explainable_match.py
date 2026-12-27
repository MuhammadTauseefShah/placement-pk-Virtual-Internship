"""Tests for Week 3 Task 2 — compute_explainable_match."""

from __future__ import annotations

import pytest

from src.matcher.ranking.explainable_match import compute_explainable_match


def test_prompt_example():
    result = compute_explainable_match(
        [" Python ", "SQL", "FastAPI"],
        ["python", "sql", "Docker", "Pytest"],
        ["FastAPI", "Redis"],
    )
    assert result == {
        "score": 50.0,
        "matched_required": ["python", "sql"],
        "missing_required": ["docker", "pytest"],
    }


def test_full_match_scores_100():
    result = compute_explainable_match(
        ["Python", "SQL", "FastAPI", "Redis"],
        ["python", "sql"],
        ["fastapi", "redis"],
    )
    assert result == {
        "score": 100.0,
        "matched_required": ["python", "sql"],
        "missing_required": [],
    }


def test_no_matches_scores_0():
    result = compute_explainable_match(
        ["Cooking"],
        ["python", "sql"],
        ["redis"],
    )
    assert result["score"] == 0.0
    assert result["matched_required"] == []
    assert result["missing_required"] == ["python", "sql"]


def test_normalization_trims_cases_and_ignores_empty_strings():
    result = compute_explainable_match(
        ["  PyThOn  ", "", "   ", "SQL"],
        ["PYTHON", " sql ", ""],
        ["  "],
    )
    assert result == {
        "score": 100.0,
        "matched_required": ["python", "sql"],
        "missing_required": [],
    }


def test_duplicates_are_removed_before_counting():
    # Candidate duplicates must not inflate matches; required duplicates must
    # not inflate the denominator.
    result = compute_explainable_match(
        ["Python", " python ", "PYTHON", "sql", "SQL"],
        ["python", "Python", "sql", " sql "],
        ["redis", "REDIS"],
    )
    assert result == {
        "score": 75.0,
        "matched_required": ["python", "sql"],
        "missing_required": [],
    }


def test_empty_required_list_uses_ratio_one():
    result = compute_explainable_match(
        ["Python"],
        [],
        ["redis"],
    )
    # req_ratio = 1.0, pref_ratio = 0.0 => 75.0
    assert result == {
        "score": 75.0,
        "matched_required": [],
        "missing_required": [],
    }


def test_empty_preferred_list_uses_ratio_one():
    result = compute_explainable_match(
        ["Python"],
        ["python", "sql"],
        [],
    )
    # req_ratio = 0.5 * 75 = 37.5; pref_ratio = 1.0 * 25 = 25 => 62.5
    assert result == {
        "score": 62.5,
        "matched_required": ["python"],
        "missing_required": ["sql"],
    }


def test_both_required_and_preferred_empty_scores_100_without_zero_division():
    result = compute_explainable_match([], [], [])
    assert result == {
        "score": 100.0,
        "matched_required": [],
        "missing_required": [],
    }


def test_all_lists_empty_with_duplicates_no_error():
    result = compute_explainable_match(["", "  "], ["", ""], ["  ", ""])
    assert result == {
        "score": 100.0,
        "matched_required": [],
        "missing_required": [],
    }


def test_output_is_sorted():
    result = compute_explainable_match(
        ["SQL", "Python", "Docker"],
        ["pytest", "python", "sql", "docker"],
        ["redis", "fastapi"],
    )
    assert result["matched_required"] == ["docker", "python", "sql"]
    assert result["missing_required"] == ["pytest"]
    assert result["matched_required"] == sorted(result["matched_required"])
    assert result["missing_required"] == sorted(result["missing_required"])


def test_rounding_to_one_decimal():
    candidate = ["python"]
    required = ["python", "sql", "docker"]  # 1/3 * 75 = 25.0
    preferred = ["redis"]                   # 0/1 * 25 = 0.0
    result = compute_explainable_match(candidate, required, preferred)
    assert result["score"] == 25.0


@pytest.mark.parametrize(
    "candidate,required,preferred,expected",
    [
        (["a"], ["a"], ["b"], 75.0),
        (["a"], ["a", "b"], ["b"], 37.5),
        (["b"], ["a", "b"], ["b"], 62.5),
        (["a", "b"], ["a", "b", "c"], ["x"], 50.0),
        (["x"], ["a", "b"], ["x"], 25.0),
    ],
)
def test_score_formula_cases(candidate, required, preferred, expected):
    assert compute_explainable_match(candidate, required, preferred)["score"] == expected
