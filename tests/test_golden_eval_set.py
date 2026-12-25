"""Checks for the frozen Week 2 Task 3 Golden Evaluation Set (v1)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
JSONL_PATH = REPO_ROOT / "data" / "golden_eval_set.v1.jsonl"
SHA_PATH = REPO_ROOT / "data" / "golden_eval_set.v1.sha256"
MANIFEST_PATH = REPO_ROOT / "data" / "golden_eval_set.v1.manifest.json"


def _load_rows():
    return [
        json.loads(line)
        for line in JSONL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_checksum_matches_frozen_file():
    actual = hashlib.sha256(JSONL_PATH.read_bytes()).hexdigest()
    expected = SHA_PATH.read_text(encoding="utf-8").strip()
    assert actual == expected
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["sha256"] == actual


def test_size_and_ranking_groups_are_ready_for_ndcg():
    rows = _load_rows()
    assert len(rows) == 120
    jobs = Counter(row["job_id"] for row in rows)
    assert len(jobs) == 12
    assert set(jobs.values()) == {10}
    assert len({row["pair_id"] for row in rows}) == 120
    assert len({row["candidate_id"] for row in rows}) == 120


def test_label_distribution_matches_spec():
    rows = _load_rows()
    assert Counter(row["gold_label"] for row in rows) == {0: 36, 1: 24, 2: 36, 3: 24}


def test_role_families_are_balanced():
    rows = _load_rows()
    assert Counter(row["role_family"] for row in rows) == {
        "ai_ml": 30,
        "backend": 30,
        "frontend": 30,
        "data": 30,
    }


def test_hard_negatives_are_at_least_20_percent_and_never_relevant():
    rows = _load_rows()
    hard_negatives = [row for row in rows if row["hard_negative"]]
    assert len(hard_negatives) == 30
    assert len(hard_negatives) / len(rows) >= 0.20
    for row in hard_negatives:
        assert row["gold_label"] == 0
        assert set(row["observed_skills"]) & set(row["required_skills"]) == set()


def test_keyword_traps_and_fresh_grad_quotas():
    rows = _load_rows()
    assert sum(1 for row in rows if row["keyword_trap"]) >= 12

    fresh = [row for row in rows if row["candidate_profile"] == "fresh_grad"]
    assert len(fresh) == 36
    fresh_labels = Counter(row["gold_label"] for row in fresh)
    assert fresh_labels[3] >= 6
    assert fresh_labels[2] >= 12


def test_resume_length_buckets_are_consistent():
    rows = _load_rows()
    counts = Counter(row["resume_length_bucket"] for row in rows)
    assert counts == {"short": 36, "medium": 48, "long": 36}
    for row in rows:
        wc = row["resume_word_count"]
        expected = "short" if wc <= 120 else "medium" if wc <= 250 else "long"
        assert row["resume_length_bucket"] == expected


def test_required_scoring_fields_exist():
    rows = _load_rows()
    required_fields = {
        "pair_id",
        "candidate_id",
        "job_id",
        "role_family",
        "resume_text",
        "job_description",
        "observed_skills",
        "required_skills",
        "preferred_skills",
        "candidate_years_exp",
        "job_min_years",
        "job_max_years",
        "gold_label",
    }
    for row in rows:
        assert required_fields <= set(row)
        assert row["required_skills"]
        assert row["preferred_skills"]
