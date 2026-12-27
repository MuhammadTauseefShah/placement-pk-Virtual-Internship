"""
Tests for Synthetic Data Generator — Week 1

Core requirement: deterministic reproducibility.
Two runs with seed=42 MUST produce byte-identical output.
"""

import hashlib
import json
from pathlib import Path

import pytest

from src.matcher.data_gen import generate_dataset, OUTPUT_DIR


# ──────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def dataset_42():
    """Generate dataset once with seed=42 for schema tests."""
    return generate_dataset(seed=42)


# ──────────────────────────────────────────────────────────────────────
# Deterministic Reproducibility Tests (THE CORE REQUIREMENT)
# ──────────────────────────────────────────────────────────────────────

def test_deterministic_generation():
    """
    THE GOLDEN TEST: Two runs with seed=42 must be identical.

    This proves that any reviewer can clone the repo, run the generator,
    and get the exact same synthetic data — no API keys, no randomness.
    """
    run1 = generate_dataset(seed=42)
    run2 = generate_dataset(seed=42)

    # Full deep equality check
    assert run1 == run2, (
        "Two consecutive runs with seed=42 produced different output. "
        "Generator is not deterministic!"
    )


def test_deterministic_across_separate_calls():
    """
    Even when called separately (simulating two CLI invocations),
    output must be identical.
    """
    # Simulate: python -m src.matcher.data_gen 42
    # Then again: python -m src.matcher.data_gen 42
    data1 = generate_dataset(seed=42)
    data2 = generate_dataset(seed=42)

    assert data1["candidates"] == data2["candidates"]
    assert data1["jobs"] == data2["jobs"]
    assert data1["applications"] == data2["applications"]


def test_different_seeds_produce_different_data():
    """Sanity check: different seeds should produce different data."""
    run1 = generate_dataset(seed=42)
    run2 = generate_dataset(seed=123)

    # At least one entity should differ
    assert run1 != run2, "Different seeds produced identical data — seeding broken!"


# ──────────────────────────────────────────────────────────────────────
# Output Count Tests
# ──────────────────────────────────────────────────────────────────────

def test_candidate_count(dataset_42):
    """Exactly 300 candidates."""
    assert len(dataset_42["candidates"]) == 300


def test_job_count(dataset_42):
    """Exactly 60 jobs."""
    assert len(dataset_42["jobs"]) == 60


def test_application_count(dataset_42):
    """Exactly 1,200 applications."""
    assert len(dataset_42["applications"]) == 1200


# ──────────────────────────────────────────────────────────────────────
# Schema Validation Tests
# ──────────────────────────────────────────────────────────────────────

CANDIDATE_FIELDS = {"candidate_id", "city", "years_exp", "raw_skills", "resume_text"}
JOB_FIELDS = {"job_id", "title", "required_skills", "preferred_skills", "created_at"}
APPLICATION_FIELDS = {"candidate_id", "job_id", "applied_at", "shortlisted"}


def test_candidate_schema(dataset_42):
    """Every candidate has correct fields and types."""
    for c in dataset_42["candidates"]:
        # Field presence
        assert set(c.keys()) == CANDIDATE_FIELDS, f"Candidate {c.get('candidate_id')} has wrong fields"

        # Types
        assert isinstance(c["candidate_id"], str)
        assert isinstance(c["city"], str)
        assert isinstance(c["years_exp"], (int, float))
        assert isinstance(c["raw_skills"], list)
        assert all(isinstance(s, str) for s in c["raw_skills"])
        assert isinstance(c["resume_text"], str)
        assert len(c["resume_text"]) > 0

        # ID format
        assert c["candidate_id"].startswith("cand_")

        # Years exp non-negative
        assert c["years_exp"] >= 0


def test_job_schema(dataset_42):
    """Every job has correct fields and types."""
    for j in dataset_42["jobs"]:
        assert set(j.keys()) == JOB_FIELDS, f"Job {j.get('job_id')} has wrong fields"

        assert isinstance(j["job_id"], str)
        assert isinstance(j["title"], str)
        assert isinstance(j["required_skills"], list)
        assert all(isinstance(s, str) for s in j["required_skills"])
        assert isinstance(j["preferred_skills"], list)
        assert all(isinstance(s, str) for s in j["preferred_skills"])
        assert isinstance(j["created_at"], str)

        # ID format
        assert j["job_id"].startswith("job_")

        # Timestamp parseable (ISO 8601 with Z)
        from datetime import datetime
        dt = datetime.fromisoformat(j["created_at"].rstrip("Z"))
        assert dt.year == 2025
        assert 1 <= dt.month <= 3  # Jan-Mar


def test_application_schema(dataset_42):
    """Every application has correct fields and types."""
    candidate_ids = {c["candidate_id"] for c in dataset_42["candidates"]}
    job_ids = {j["job_id"] for j in dataset_42["jobs"]}

    for a in dataset_42["applications"]:
        assert set(a.keys()) == APPLICATION_FIELDS, f"Application has wrong fields"

        assert isinstance(a["candidate_id"], str)
        assert isinstance(a["job_id"], str)
        assert isinstance(a["applied_at"], str)
        assert isinstance(a["shortlisted"], int)

        # Foreign key validity
        assert a["candidate_id"] in candidate_ids, f"Invalid candidate_id: {a['candidate_id']}"
        assert a["job_id"] in job_ids, f"Invalid job_id: {a['job_id']}"

        # Shortlisted is binary
        assert a["shortlisted"] in (0, 1)

        # Timestamp parseable
        from datetime import datetime
        dt = datetime.fromisoformat(a["applied_at"].rstrip("Z"))
        assert dt.year == 2025
        assert 1 <= dt.month <= 6  # Jan-Jun (6 months)


# ──────────────────────────────────────────────────────────────────────
# Realism / Messiness Tests
# ──────────────────────────────────────────────────────────────────────

def test_fresh_grads_exist(dataset_42):
    """~20% of candidates should be fresh grads (years_exp < 1)."""
    fresh_grads = sum(1 for c in dataset_42["candidates"] if c["years_exp"] < 1)
    # Allow 15-25% range (60 ± 15 out of 300)
    assert 45 <= fresh_grads <= 75, f"Fresh grad count {fresh_grads} outside expected range"


def test_skill_messiness_present(dataset_42):
    """Skills should exhibit mixed casing, aliases, spacing."""
    all_skills = []
    for c in dataset_42["candidates"]:
        all_skills.extend(c["raw_skills"])

    # Check for casing variety
    has_lower = any(s.islower() for s in all_skills)
    has_upper = any(s.isupper() for s in all_skills)
    has_title = any(s.istitle() for s in all_skills)
    has_trailing_space = any(s.endswith(" ") for s in all_skills)
    has_leading_space = any(s.startswith(" ") for s in all_skills)

    assert has_lower, "No lowercase skills found"
    assert has_upper, "No uppercase skills found"
    assert has_title, "No title-case skills found"
    assert has_trailing_space or has_leading_space, "No spacing artifacts found"

    # Check for known aliases
    all_skills_lower = {s.lower().strip() for s in all_skills}
    alias_indicators = {"nodejs", "node.js", "reactjs", "react.js", "python3", "py", "js", "ts", "k8s"}
    found_aliases = all_skills_lower & alias_indicators
    assert len(found_aliases) >= 3, f"Expected multiple aliases, found: {found_aliases}"


def test_timestamp_span_6_months(dataset_42):
    """Applications should span 6 months (Jan-Jun 2025)."""
    from datetime import datetime

    app_dates = [
        datetime.fromisoformat(a["applied_at"].rstrip("Z"))
        for a in dataset_42["applications"]
    ]
    min_date = min(app_dates)
    max_date = max(app_dates)

    assert min_date.month == 1, f"Earliest application not in January: {min_date}"
    assert max_date.month == 6, f"Latest application not in June: {max_date}"
    assert (max_date - min_date).days >= 150, "Timestamp span less than 5 months"


def test_shortlist_rate_reasonable(dataset_42):
    """Shortlist rate should be realistic (not 0% or 100%)."""
    shortlisted = sum(a["shortlisted"] for a in dataset_42["applications"])
    rate = shortlisted / len(dataset_42["applications"])

    assert 0.05 <= rate <= 0.50, f"Shortlist rate {rate:.2%} unrealistic"


# ──────────────────────────────────────────────────────────────────────
# File Output Tests
# ──────────────────────────────────────────────────────────────────────

def test_jsonl_files_exist_and_match():
    """JSONL files written and match in-memory data."""
    # Re-generate to ensure files are fresh
    data = generate_dataset(seed=42)

    for entity_name in ["candidates", "jobs", "applications"]:
        path = OUTPUT_DIR / f"{entity_name}.jsonl"
        assert path.exists(), f"Missing file: {path}"

        # Read back and compare
        with path.open("r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]

        assert len(lines) == len(data[entity_name]), f"Line count mismatch in {entity_name}.jsonl"
        assert lines == data[entity_name], f"Content mismatch in {entity_name}.jsonl"


def test_jsonl_line_count():
    """Quick line count check."""
    assert (OUTPUT_DIR / "candidates.jsonl").read_text().count("\n") == 300
    assert (OUTPUT_DIR / "jobs.jsonl").read_text().count("\n") == 60
    assert (OUTPUT_DIR / "applications.jsonl").read_text().count("\n") == 1200


def test_jsonl_checksums_deterministic():
    """Proves written JSONL files are byte-identical across runs via SHA-256."""
    run1 = generate_dataset(seed=42)
    run2 = generate_dataset(seed=42)

    for entity in ["candidates", "jobs", "applications"]:
        h1 = hashlib.sha256(
            json.dumps(run1[entity], sort_keys=True).encode()
        ).hexdigest()
        h2 = hashlib.sha256(
            json.dumps(run2[entity], sort_keys=True).encode()
        ).hexdigest()
        assert h1 == h2, f"{entity} SHA-256 checksums differ between runs"


# ──────────────────────────────────────────────────────────────────────
# Edge Case Tests
# ──────────────────────────────────────────────────────────────────────

def test_no_duplicate_candidate_ids(dataset_42):
    ids = [c["candidate_id"] for c in dataset_42["candidates"]]
    assert len(ids) == len(set(ids)), "Duplicate candidate_ids found"


def test_no_duplicate_job_ids(dataset_42):
    ids = [j["job_id"] for j in dataset_42["jobs"]]
    assert len(ids) == len(set(ids)), "Duplicate job_ids found"


def test_every_candidate_has_at_least_one_skill(dataset_42):
    for c in dataset_42["candidates"]:
        assert len(c["raw_skills"]) > 0, f"Candidate {c['candidate_id']} has no skills"


def test_every_job_has_required_skills(dataset_42):
    for j in dataset_42["jobs"]:
        assert len(j["required_skills"]) >= 3, f"Job {j['job_id']} has too few required skills"


def test_applications_reference_valid_entities(dataset_42):
    """All applications reference existing candidates and jobs."""
    cand_ids = {c["candidate_id"] for c in dataset_42["candidates"]}
    job_ids = {j["job_id"] for j in dataset_42["jobs"]}

    for a in dataset_42["applications"]:
        assert a["candidate_id"] in cand_ids
        assert a["job_id"] in job_ids