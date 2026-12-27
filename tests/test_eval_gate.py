"""Offline ranking quality gates for the frozen Week 2 benchmark."""

from scripts.evaluate_ranker import run_benchmark


def test_hybrid_precision_at_5_meets_quality_floor():
    precision = run_benchmark()["hybrid"]["precision_at_5"]
    assert precision >= 0.75, f"Precision@5 regressed: {precision:.4f}"


def test_hybrid_ndcg_at_10_meets_quality_floor():
    ndcg = run_benchmark()["hybrid"]["ndcg_at_10"]
    assert ndcg >= 0.80, f"NDCG@10 regressed: {ndcg:.4f}"
