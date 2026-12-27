"""
Tests for the Week 3 hybrid matcher.

Covers:
  - mandatory-skill cap (< 0.50) and exact boundary (0.50 not capped)
  - all component scores and final scores stay in bounds
  - config validation and config-driven weights (no magic numbers)
  - deterministic, reproducible scoring
  - skill canonicalization and false-positive guards
"""

from __future__ import annotations

import copy
import json

import pytest

from src.matcher.ranking.hybrid_matcher import (
    DEFAULT_CONFIG_PATH,
    HybridMatcher,
    canonicalize_skill,
    canonicalize_skills,
    load_config,
)


REQUIRED = ["python", "fastapi", "sql", "pytest"]
PREFERRED = ["docker", "postgresql"]
DESCRIPTION = "We need a backend engineer with Python FastAPI SQL Pytest and Docker."
RESUME_TEXT = "Backend developer building Python FastAPI SQL Pytest services with Docker."


def make_job(**overrides):
    job = {
        "required_skills": REQUIRED,
        "preferred_skills": PREFERRED,
        "description": DESCRIPTION,
        "min_years": 0,
        "max_years": 3,
    }
    job.update(overrides)
    return job


def make_candidate(**overrides):
    candidate = {
        "skills": REQUIRED + PREFERRED,
        "resume_text": RESUME_TEXT,
        "years_exp": 1.0,
    }
    candidate.update(overrides)
    return candidate


@pytest.fixture
def matcher():
    return HybridMatcher()


def write_config(tmp_path, config):
    path = tmp_path / "ranking_config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


# ──────────────────────────────────────────────────────────────────────
# Config loading & validation
# ──────────────────────────────────────────────────────────────────────

def test_default_config_loads_and_weights_sum_to_one():
    config = load_config()
    weights = config["weights"]
    assert set(weights) == {
        "mandatory_skill_coverage",
        "preferred_skill_coverage",
        "text_similarity_cosine",
        "experience_alignment",
    }
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["mandatory_skill_coverage"] == pytest.approx(0.55)
    assert config["cap"]["mandatory_coverage_threshold"] == pytest.approx(0.50)
    assert config["cap"]["max_score"] == pytest.approx(55.0)


def test_config_rejects_weights_not_summing_to_one(tmp_path):
    config = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    config = copy.deepcopy(config)
    config["weights"]["mandatory_skill_coverage"] = 0.90
    with pytest.raises(ValueError, match="sum to 1.0"):
        load_config(write_config(tmp_path, config))


def test_config_rejects_negative_weight(tmp_path):
    config = copy.deepcopy(json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")))
    config["weights"]["mandatory_skill_coverage"] = -0.10
    config["weights"]["preferred_skill_coverage"] = 0.85
    with pytest.raises(ValueError, match="non-negative"):
        load_config(write_config(tmp_path, config))


def test_config_rejects_out_of_range_cap_threshold(tmp_path):
    config = copy.deepcopy(json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")))
    config["cap"]["mandatory_coverage_threshold"] = 1.5
    with pytest.raises(ValueError, match="mandatory_coverage_threshold"):
        load_config(write_config(tmp_path, config))


def test_config_rejects_out_of_range_cap_max_score(tmp_path):
    config = copy.deepcopy(json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")))
    config["cap"]["max_score"] = 120.0
    with pytest.raises(ValueError, match="max_score"):
        load_config(write_config(tmp_path, config))


def test_config_rejects_bad_ngram_range(tmp_path):
    config = copy.deepcopy(json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")))
    config["tfidf"]["ngram_range"] = [3, 1]
    with pytest.raises(ValueError, match="ngram_range"):
        load_config(write_config(tmp_path, config))


# ──────────────────────────────────────────────────────────────────────
# Mandatory-skill cap
# ──────────────────────────────────────────────────────────────────────

def test_perfect_match_scores_100_without_cap(matcher):
    skill_description = "python fastapi sql pytest docker postgresql"
    candidate = make_candidate(resume_text=skill_description)
    result = matcher.score(candidate, make_job(description=skill_description))
    assert result["final_score"] == pytest.approx(100.0)
    assert result["breakdown"]["mandatory_skill_coverage"] == pytest.approx(1.0)
    assert result["breakdown"]["cap_applied"] is False
    assert result["missing_required"] == []
    assert result["matched_required"] == sorted(REQUIRED)


def test_mandatory_cap_applies_below_half_coverage(matcher):
    # 1 of 4 required skills => 0.25, below the 0.50 threshold.
    candidate = make_candidate(skills=["python"] + PREFERRED, resume_text=DESCRIPTION)
    result = matcher.score(
        candidate,
        make_job(description="python docker postgresql"),
    )

    breakdown = result["breakdown"]
    assert breakdown["mandatory_skill_coverage"] == pytest.approx(0.25)
    assert breakdown["preferred_skill_coverage"] == pytest.approx(1.0)
    assert breakdown["raw_score"] > 55.0
    assert breakdown["cap_applied"] is True
    assert result["final_score"] == pytest.approx(55.0)
    assert result["matched_required"] == ["python"]
    assert result["missing_required"] == sorted(set(REQUIRED) - {"python"})


def test_mandatory_coverage_exactly_half_is_not_capped(matcher):
    # 2 of 4 required skills => 0.50, boundary is strictly "< 0.50".
    candidate = make_candidate(
        skills=["python", "fastapi"] + PREFERRED,
        resume_text=DESCRIPTION,
    )
    result = matcher.score(candidate, make_job())

    breakdown = result["breakdown"]
    assert breakdown["mandatory_skill_coverage"] == pytest.approx(0.50)
    assert breakdown["cap_applied"] is False
    assert breakdown["raw_score"] > 55.0
    assert result["final_score"] == pytest.approx(breakdown["raw_score"])


def test_guardrail_caps_even_with_perfect_everything_else(matcher):
    # Only 1 of 3 required skills => 0.3333; text similarity, preferred,
    # and experience are all perfect, but final still may not exceed 55.
    job = make_job(
        required_skills=["python", "fastapi", "sql"],
        description="python docker postgresql",
    )
    candidate = make_candidate(skills=["python"] + PREFERRED)
    candidate["resume_text"] = job["description"]
    result = matcher.score(candidate, job)
    assert result["breakdown"]["mandatory_skill_coverage"] < 0.50
    assert result["breakdown"]["cap_applied"] is True
    assert result["final_score"] == pytest.approx(55.0)


# ──────────────────────────────────────────────────────────────────────
# Component and final score bounds
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "candidate,job",
    [
        (make_candidate(), make_job()),
        (make_candidate(skills=[]), make_job()),
        (make_candidate(skills=["unrelated"]), make_job()),
        (make_candidate(skills=["python"]), make_job()),
        (make_candidate(resume_text=""), make_job()),
        (make_candidate(skills=[], resume_text=""), make_job(required_skills=[], preferred_skills=[])),
        (make_candidate(resume_text="the and or but"), make_job(description="the and or but")),
        (make_candidate(skills=[], years_exp=50), make_job(min_years=0, max_years=2)),
        (make_candidate(skills=["python"], years_exp=-3), make_job()),
        (make_candidate(skills=[None, 123, "Python"]), make_job()),
    ],
)
def test_final_and_component_scores_stay_in_bounds(matcher, candidate, job):
    result = matcher.score(candidate, job)
    assert 0.0 <= result["final_score"] <= 100.0

    breakdown = result["breakdown"]
    for component in (
        "mandatory_skill_coverage",
        "preferred_skill_coverage",
        "text_similarity_cosine",
        "experience_alignment",
    ):
        assert 0.0 <= breakdown[component] <= 1.0
    assert 0.0 <= breakdown["weighted_score"] <= 100.0
    assert 0.0 <= breakdown["raw_score"] <= 100.0
    assert isinstance(breakdown["cap_applied"], bool)


def test_component_bounds_with_empty_required_and_preferred(matcher):
    result = matcher.score(
        make_candidate(skills=[]),
        make_job(required_skills=[], preferred_skills=[]),
    )
    assert result["breakdown"]["mandatory_skill_coverage"] == pytest.approx(1.0)
    assert result["breakdown"]["preferred_skill_coverage"] == pytest.approx(1.0)
    assert 0.0 <= result["final_score"] <= 100.0


def test_text_similarity_empty_text_is_zero(matcher):
    result = matcher.score(make_candidate(resume_text=""), make_job())
    assert result["breakdown"]["text_similarity_cosine"] == pytest.approx(0.0)


def test_experience_alignment_bounds(matcher):
    in_band = matcher.score(make_candidate(years_exp=2), make_job(min_years=0, max_years=3))
    assert in_band["breakdown"]["experience_alignment"] == pytest.approx(1.0)

    under = matcher.score(make_candidate(years_exp=0), make_job(min_years=5, max_years=9))
    assert 0.0 <= under["breakdown"]["experience_alignment"] < 1.0

    over = matcher.score(make_candidate(years_exp=30), make_job(min_years=0, max_years=2))
    assert 0.0 <= over["breakdown"]["experience_alignment"] <= 1.0


# ──────────────────────────────────────────────────────────────────────
# Output contract, determinism, config-driven weights
# ──────────────────────────────────────────────────────────────────────

def test_output_contract_keys(matcher):
    result = matcher.score(make_candidate(), make_job())
    assert {
        "final_score",
        "matched_required",
        "missing_required",
        "matched_preferred",
        "missing_preferred",
        "breakdown",
    } <= set(result)
    assert {
        "mandatory_skill_coverage",
        "preferred_skill_coverage",
        "text_similarity_cosine",
        "experience_alignment",
        "weighted_score",
        "raw_score",
        "cap_applied",
    } <= set(result["breakdown"])


def test_output_lists_are_sorted_and_unique(matcher):
    result = matcher.score(
        make_candidate(skills=["SQL", "python", "Python3", "docker", "unrelated"]),
        make_job(),
    )
    assert result["matched_required"] == sorted(set(result["matched_required"]))
    assert result["missing_required"] == sorted(set(result["missing_required"]))
    assert result["matched_preferred"] == sorted(set(result["matched_preferred"]))


def test_scoring_is_deterministic(matcher):
    candidate = make_candidate(skills=["python", "sql"])
    job = make_job()
    first = matcher.score(candidate, job)
    second = matcher.score(candidate, job)
    assert first == second


def test_changing_weights_in_config_changes_score(tmp_path):
    base = copy.deepcopy(json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")))
    config_a = copy.deepcopy(base)
    config_a["weights"] = {
        "mandatory_skill_coverage": 1.0,
        "preferred_skill_coverage": 0.0,
        "text_similarity_cosine": 0.0,
        "experience_alignment": 0.0,
    }
    config_b = copy.deepcopy(base)
    config_b["weights"] = {
        "mandatory_skill_coverage": 0.0,
        "preferred_skill_coverage": 1.0,
        "text_similarity_cosine": 0.0,
        "experience_alignment": 0.0,
    }

    candidate = make_candidate(skills=["python", "docker"])
    job = make_job()

    (tmp_path / "a").mkdir(exist_ok=True)
    (tmp_path / "b").mkdir(exist_ok=True)
    matcher_a = HybridMatcher(write_config(tmp_path / "a", config_a))
    matcher_b = HybridMatcher(write_config(tmp_path / "b", config_b))
    result_a = matcher_a.score(candidate, job)["final_score"]
    result_b = matcher_b.score(candidate, job)["final_score"]
    assert result_a != result_b
    # Config A scores only mandatory coverage 0.25 => 25.0 (cap 55 doesn't bite).
    assert result_a == pytest.approx(25.0)
    # Config B scores only preferred coverage 0.50 => 50.0.
    assert result_b == pytest.approx(50.0)


# ──────────────────────────────────────────────────────────────────────
# Skill normalization & false-positive traps
# ──────────────────────────────────────────────────────────────────────

def test_canonicalize_punctuation_and_alias_variants():
    assert canonicalize_skill("NodeJS") == canonicalize_skill("Node.js") == "nodejs"
    assert canonicalize_skill("scikit learn") == "scikit-learn"
    assert canonicalize_skill("C++") == "cpp"
    assert canonicalize_skill("C#") == "csharp"
    assert canonicalize_skill(".NET") == "dotnet"
    assert canonicalize_skills(["Vue 3", "python3", "cpp"]) == {"vue", "python", "cpp"}


def test_structured_skill_aliases_match_required_skills(matcher):
    job = make_job(required_skills=["python", "nodejs", "cpp", "scikit-learn"])
    candidate = make_candidate(skills=["Python3", "NodeJS", "C++", "sklearn"])
    result = matcher.score(candidate, job)
    assert result["matched_required"] == ["cpp", "nodejs", "python", "scikit-learn"]
    assert result["missing_required"] == []
    assert result["breakdown"]["mandatory_skill_coverage"] == pytest.approx(1.0)


def test_text_extraction_respects_token_boundaries(matcher):
    # "Google" and "good" must not match the Go skill.
    job = make_job(required_skills=["go"], preferred_skills=[])
    candidate = make_candidate(
        skills=None,
        resume_text="Worked at Google Sheets & good leadership.",
    )
    result = matcher.score(candidate, job)
    assert result["matched_required"] == []
    assert result["missing_required"] == ["go"]
    assert result["breakdown"]["mandatory_skill_coverage"] == pytest.approx(0.0)
    assert result["final_score"] <= 55.0


def test_text_extraction_matches_skills_when_no_structured_list(matcher):
    job = make_job(
        required_skills=["python", "fastapi", "sql", "pytest"],
        preferred_skills=["docker"],
    )
    candidate = {
        "resume_text": "Built Python FastAPI services with SQL, pytest and Docker.",
        "years_exp": 1,
    }
    result = matcher.score(candidate, job)
    assert result["matched_required"] == ["fastapi", "pytest", "python", "sql"]
    assert result["missing_required"] == []
    assert "docker" in result["matched_preferred"]


def test_invalid_candidate_or_job_type_raises(matcher):
    with pytest.raises(TypeError):
        matcher.score("not-a-dict", make_job())
    with pytest.raises(TypeError):
        matcher.score(make_candidate(), "not-a-dict")
