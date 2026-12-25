# Engineering RFC: Smart Resume-to-Job Matching Assistant

**Author:** placement.pk Virtual Internship  
**Date:** 2026-01-01  
**Status:** Draft — Week 1 Task 2  
**Scale:** 50,000 candidates × 5,000 active jobs

---

## 1. Two-Stage Architecture Flow

Comparing 50,000 candidates against 5,000 jobs produces 250 million pairs. At 1 ms per comparison, one search takes roughly 69 hours. A two-stage funnel discards irrelevant pairs before scoring.

### Stage 1 — Fast Recall (< 25 ms)

A skill inverted index maps each canonical skill to a sorted list of candidate IDs:

| Skill | Candidate IDs |
|-------|---------------|
| python | cand_001, cand_045, cand_102, ... |
| postgresql | cand_001, cand_089, cand_210, ... |
| docker | cand_001, cand_203, cand_210, ... |

When a job requires `python` and `postgresql`, Stage 1 intersects their ID lists. If fewer than 100 candidates remain, the index expands to preferred skills until roughly 100 survivors remain or the index is exhausted.

An inverted index is preferred over vector search because it is auditable: recruiters can trace exactly which skill pulled a candidate into the top 100. Vector search remains a future enhancement.

### Stage 2 — Explainable Re-Ranker (< 125 ms)

Only the ~100 survivors receive detailed scoring through transparent, weighted signals:

| Component | Weight | Purpose |
|-----------|--------|---------|
| Required skills matched | 60 points | Core job requirements dominate |
| Preferred skills matched | 25 points | Differentiating factor |
| Experience relevance | 10 points | Seniority alignment |
| Mandatory skills penalty | Variable | Cap when ≥50% of required skills are missing |

Without the mandatory cap, a candidate with polished prose but zero required skills could earn a misleadingly high score through text similarity. Missing half or more of the mandatory skills hard-caps the score at 40.

### Latency SLO

| Stage | Target | Cumulative |
|-------|--------|------------|
| Stage 1 Recall | < 25 ms | < 25 ms |
| Stage 2 Re-rank | < 100 ms | < 125 ms |
| Serialization and overhead | < 25 ms | **< 150 ms p95** |

If an ML component cannot load, Stage 2 reverts to deterministic rule-based scoring (pure skill-overlap arithmetic). The endpoint always returns an explainable score within the latency budget.

---

## 2. Canonical Skill Taxonomy Design

Raw skill strings contain variants (`"Vue3"`, `"Vue.js"`, `"Vue JS"`). A canonical taxonomy collapses each variant into one official name.

### Alias Mappings

| Alias Variants | Canonical Name |
|----------------|----------------|
| Vue3, Vue.js, VueJS, vue.js | vue |
| scikit-learn, sklearn | scikit-learn |
| Postgres, PostgreSQL, PG | postgresql |
| Node.js, NodeJS, nodejs, NODE.JS | node.js |
| React.js, ReactJS, react.js | react |
| Python3, python, PYTHON, py | python |
| AWS, Amazon Web Services | aws |
| C++, CPP, Cplusplus | c++ |
| Docker, docker, DOCKER | docker |
| Kubernetes, k8s, K8s | kubernetes |

### Mandatory versus Preferred Skills

Mandatory skills come from `required_skills`. Their absence directly lowers the score and activates the 50% cap penalty above.

Preferred skills come from `preferred_skills`. They award bonus points only; their absence never triggers a penalty.

Before matching, every skill string is lowercased and stripped of whitespace.

---

## 3. Explainable API JSON Contract

The FastAPI endpoint `POST /match` returns:

```json
{
  "candidate_id": "cand_0001",
  "job_id": "job_042",
  "score": 78,
  "score_breakdown": {
    "required_match": 48,
    "preferred_match": 18,
    "experience_bonus": 6,
    "mandatory_penalty": 0
  },
  "matched_required": ["python", "postgresql", "docker"],
  "missing_required": ["kubernetes", "aws"],
  "matched_preferred": ["react"],
  "missing_preferred": ["terraform"],
  "upskilling_tip": "Learn Kubernetes and AWS to reach 90%+ match for this role.",
  "model_version": "matcher-v1.0.0",
  "latency_ms": 112,
  "stage1_recall_count": 100,
  "stage2_reranked_count": 100
}
```

### Field Definitions

| Field | Meaning |
|-------|---------|
| `score` | Final 0–100 match rating shown to the recruiter |
| `score_breakdown` | Itemized arithmetic explaining score derivation |
| `matched_required` / `missing_required` | Mandatory skills present or absent |
| `matched_preferred` / `missing_preferred` | Optional skills present or absent |
| `upskilling_tip` | Concrete guidance for candidate improvement |
| `model_version` | Version tag for auditing and reproducibility |
| `latency_ms` | Measured response time demonstrating SLO compliance |
| `stage1_recall_count` / `stage2_reranked_count` | Funnel transparency metrics |

No score component is opaque; every point traces to a specific input.

---

## 4. Anti-Leakage Split, Fairness & Fallback Policy

### Chronological Train/Validation/Test Split

Historical application data must never be split randomly. Random partitioning allows future outcomes (June applications) to contaminate training (January model), producing inflated accuracy.

**Approved temporal split:**
- **Train:** January through April
- **Validation:** May
- **Test:** June

This mirrors production reality: train on the past, validate on the near future, test on the distant future.

### Fairness: Excluded Proxy Features

The following attributes are prohibited from scoring:
- City (encodes neighborhood stereotypes)
- Gender or name
- Age
- University name (encodes elitism)
- Photographs or any personally identifiable information

Scoring relies exclusively on canonical skills, required/preferred alignment, and neutral experience relevance.

### Fallback Policy

When an embedding model or language model fails to initialize, the system switches to rule-based scoring: pure skill-overlap arithmetic without ML or LLM components. It always emits a valid 0–100 score with `matched_required`, `missing_required`, and an `upskilling_tip`, while maintaining the sub-150 ms p95 latency target.

---

**End of RFC**