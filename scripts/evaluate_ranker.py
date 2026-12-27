"""
Offline comparison: Baseline keyword overlap vs. Hybrid Matcher.

Uses the frozen Week 2 golden evaluation set:
  data/golden_eval_set.v1.jsonl   (12 shared jobs x 10 candidates = 120 pairs)
  data/golden_eval_set.v1.sha256  (checksum verified before evaluation)

Baseline: pure keyword overlap
  Checks each required/preferred skill string as a raw case-insensitive
  substring in resume_text, weighted 80% mandatory / 20% preferred.
  No alias normalization, no TF-IDF similarity, no experience alignment.

Hybrid: src/matcher/ranking/hybrid_matcher.py (config-driven weights + cap).

Metrics (averaged across the 12 jobs):
  - Precision@5: fraction of top-5 candidates with gold_label >= 2.
  - NDCG@10: graded relevance gain 2**label - 1, discounted by
    1 / log2(position + 1), normalised by the ideal ordering.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.matcher.ranking.hybrid_matcher import DEFAULT_CONFIG_PATH, HybridMatcher  # noqa: E402

GOLDEN_JSONL = REPO_ROOT / "data" / "golden_eval_set.v1.jsonl"
GOLDEN_SHA = REPO_ROOT / "data" / "golden_eval_set.v1.sha256"

BASELINE_MANDATORY_WEIGHT = 0.8
BASELINE_PREFERRED_WEIGHT = 0.2


def verify_checksum(jsonl_path: Path, sha_path: Path) -> str:
    """Abort if the frozen golden file no longer matches its SHA-256."""
    expected = sha_path.read_text(encoding="utf-8").strip().split()[0].lower()
    actual = hashlib.sha256(jsonl_path.read_bytes()).hexdigest().lower()
    if actual != expected:
        raise RuntimeError(
            f"Golden set checksum mismatch: expected {expected}, got {actual}. "
            "Refusing to evaluate a modified frozen holdout."
        )
    return actual


def load_golden_set(
    jsonl_path: Path = GOLDEN_JSONL,
    sha_path: Path = GOLDEN_SHA,
) -> list[dict[str, Any]]:
    verify_checksum(jsonl_path, sha_path)
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("Golden evaluation set is empty")
    return rows


class BaselineKeywordRanker:
    """Pure keyword-overlap baseline (no normalization / TF-IDF / experience)."""

    def score(self, candidate: dict[str, Any], job: dict[str, Any]) -> float:
        text = (
            candidate.get("resume_text")
            or candidate.get("text")
            or candidate.get("description")
            or ""
        )
        lowered = text.lower() if isinstance(text, str) else ""

        required = job.get("required_skills") or []
        preferred = job.get("preferred_skills") or []

        def overlap(skills: list[str]) -> float:
            clean = [s for s in skills if isinstance(s, str) and s.strip()]
            if not clean:
                return 1.0
            hits = sum(1 for skill in clean if skill.lower() in lowered)
            return hits / len(clean)

        return 100.0 * (
            BASELINE_MANDATORY_WEIGHT * overlap(required)
            + BASELINE_PREFERRED_WEIGHT * overlap(preferred)
        )


def precision_at_k(labels: list[int], k: int = 5, threshold: int = 2) -> float:
    top = labels[:k]
    if not top:
        return 0.0
    return sum(1 for label in top if label >= threshold) / len(top)


def ndcg_at_k(ranked_labels: list[int], ideal_labels: list[int], k: int = 10) -> float:
    def dcg(labels: list[int]) -> float:
        return sum(
            (2 ** label - 1) / math.log2(position + 2)
            for position, label in enumerate(labels[:k])
        )

    ideal_dcg = dcg(sorted(ideal_labels, reverse=True))
    if ideal_dcg == 0:
        return 0.0
    return dcg(ranked_labels) / ideal_dcg


def _rank_candidates(
    pairs: list[dict[str, Any]],
    score_fn: Callable[[dict[str, Any], dict[str, Any]], float],
) -> list[dict[str, Any]]:
    scored = []
    for pair in pairs:
        candidate = {
            "candidate_id": pair["candidate_id"],
            "skills": pair["observed_skills"],
            "resume_text": pair["resume_text"],
            "years_exp": pair["candidate_years_exp"],
        }
        job = {
            "job_id": pair["job_id"],
            "required_skills": pair["required_skills"],
            "preferred_skills": pair["preferred_skills"],
            "job_description": pair["job_description"],
            "job_min_years": pair["job_min_years"],
            "job_max_years": pair["job_max_years"],
        }
        scored.append((score_fn(candidate, job), pair))
    scored.sort(key=lambda item: (-item[0], item[1]["candidate_id"]))
    return [pair for _, pair in scored]


def evaluate(
    rows: list[dict[str, Any]],
    score_fn: Callable[[dict[str, Any], dict[str, Any]], float],
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["job_id"]].append(row)

    p5_values: list[float] = []
    ndcg_values: list[float] = []
    by_family: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"precision_at_5": [], "ndcg_at_10": []}
    )

    for job_id in sorted(groups):
        pairs = groups[job_id]
        family = pairs[0]["role_family"]
        ranked = _rank_candidates(pairs, score_fn)
        ranked_labels = [p["gold_label"] for p in ranked]
        ideal_labels = [p["gold_label"] for p in pairs]

        p5 = precision_at_k(ranked_labels, k=5)
        ndcg = ndcg_at_k(ranked_labels, ideal_labels, k=10)
        p5_values.append(p5)
        ndcg_values.append(ndcg)
        by_family[family]["precision_at_5"].append(p5)
        by_family[family]["ndcg_at_10"].append(ndcg)

    def avg(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "precision_at_5": avg(p5_values),
        "ndcg_at_10": avg(ndcg_values),
        "num_jobs": len(groups),
        "by_family": {
            family: {
                "precision_at_5": avg(metrics["precision_at_5"]),
                "ndcg_at_10": avg(metrics["ndcg_at_10"]),
                "num_jobs": len(metrics["precision_at_5"]),
            }
            for family, metrics in sorted(by_family.items())
        },
    }


def run_benchmark(config_path: str | Path | None = None) -> dict[str, Any]:
    rows = load_golden_set()
    baseline = BaselineKeywordRanker()
    hybrid = HybridMatcher(config_path or DEFAULT_CONFIG_PATH)
    return {
        "baseline": evaluate(rows, baseline.score),
        "hybrid": evaluate(rows, lambda candidate, job: hybrid.score(candidate, job)["final_score"]),
        "config_path": str(config_path or DEFAULT_CONFIG_PATH),
    }


def format_table(results: dict[str, Any]) -> str:
    baseline = results["baseline"]
    hybrid = results["hybrid"]
    lines = [
        "| Ranker | Precision@5 | NDCG@10 |",
        "|---|---:|---:|",
        f"| Baseline (pure keyword overlap) | {baseline['precision_at_5']:.4f} | {baseline['ndcg_at_10']:.4f} |",
        f"| Hybrid Matcher | {hybrid['precision_at_5']:.4f} | {hybrid['ndcg_at_10']:.4f} |",
    ]
    return "\n".join(lines)


def format_family_table(results: dict[str, Any]) -> str:
    baseline = results["baseline"]["by_family"]
    hybrid = results["hybrid"]["by_family"]
    lines = [
        "| Role family | Baseline P@5 | Hybrid P@5 | Baseline NDCG@10 | Hybrid NDCG@10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for family in sorted(hybrid):
        b = baseline.get(family, {"precision_at_5": 0.0, "ndcg_at_10": 0.0})
        h = hybrid[family]
        lines.append(
            f"| {family} | {b['precision_at_5']:.4f} | {h['precision_at_5']:.4f} "
            f"| {b['ndcg_at_10']:.4f} | {h['ndcg_at_10']:.4f} |"
        )
    return "\n".join(lines)


def main() -> None:
    results = run_benchmark()
    print("## Overall (12 jobs x 10 candidates = 120 pairs)")
    print()
    print(format_table(results))
    print()
    print("## Per role family")
    print()
    print(format_family_table(results))


if __name__ == "__main__":
    main()
