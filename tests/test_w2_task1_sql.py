"""
Tests for Week 2 · Task 1 — skill supply vs. demand SQL query.

Builds a small in-memory SQLite database, executes the committed SQL file,
and verifies the dual-join / zero-match / ordering requirements.
"""

import sqlite3
from pathlib import Path

SQL_PATH = Path(__file__).resolve().parents[1] / "sql" / "week2_task1_skill_activity.sql"

SCHEMA = """
CREATE TABLE skills (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE candidate_skills (
    candidate_id INTEGER NOT NULL,
    skill_id INTEGER NOT NULL,
    verified INTEGER NOT NULL
);
CREATE TABLE job_skills (
    job_id INTEGER NOT NULL,
    skill_id INTEGER NOT NULL,
    is_active INTEGER NOT NULL
);
"""

SAMPLE_ROWS = """
INSERT INTO skills (id, name) VALUES
    (1, 'Python'),
    (2, 'Go'),
    (3, 'Rust'),
    (4, 'Docker'),
    (5, 'SQL');

INSERT INTO candidate_skills (candidate_id, skill_id, verified) VALUES
    (1, 1, 1), (2, 1, 1), (3, 1, 0),
    (1, 2, 1),
    (1, 3, 0),
    (1, 4, 1), (2, 4, 1);

INSERT INTO job_skills (job_id, skill_id, is_active) VALUES
    (1, 1, 1), (2, 1, 1), (3, 1, 0),
    (2, 2, 1),
    (4, 3, 1);
"""


def _run_query():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    conn.executescript(SAMPLE_ROWS)
    cursor = conn.execute(SQL_PATH.read_text(encoding="utf-8"))
    columns = [description[0] for description in cursor.description]
    rows = cursor.fetchall()
    conn.close()
    return columns, rows


def test_output_columns():
    columns, _ = _run_query()
    assert columns == ["skill_name", "verified_candidates", "active_jobs"]


def test_dual_join_does_not_multiply_counts():
    _, rows = _run_query()
    by_name = {row[0]: row for row in rows}
    # Python has 2 verified candidates x 2 active jobs. Without DISTINCT the
    # join would produce 4 rows per side and inflate both counts.
    assert by_name["Python"] == ("Python", 2, 2)


def test_flags_are_filtered_inside_join():
    _, rows = _run_query()
    by_name = {row[0]: row for row in rows}
    assert by_name["Go"] == ("Go", 1, 1)
    assert by_name["Rust"] == ("Rust", 0, 1)  # has only unverified candidate
    assert by_name["Docker"] == ("Docker", 2, 0)  # has no active jobs


def test_skills_with_zero_matches_are_preserved():
    _, rows = _run_query()
    by_name = {row[0]: row for row in rows}
    assert by_name["SQL"] == ("SQL", 0, 0)
    assert len(rows) == 5


def test_ordering_active_jobs_desc_then_skill_name_asc():
    _, rows = _run_query()
    assert rows == [
        ("Python", 2, 2),
        ("Go", 1, 1),
        ("Rust", 0, 1),
        ("Docker", 2, 0),
        ("SQL", 0, 0),
    ]
