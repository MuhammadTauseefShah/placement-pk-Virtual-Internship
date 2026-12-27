# Week 2 · Task 3 — Golden Evaluation Set Specification

**Status:** Draft v1.0 (pre-freeze)
**Owner:** Placement.pk Virtual Internship — Resume Matcher AI
**Purpose:** Define a frozen, human-labelled golden evaluation set that every Week 3 ranker experiment is scored against on the same yardstick.

---

## 1. Why This Document Exists

A hybrid ranker can look good on a hand-picked demo and still be worse than a basic keyword search in production. To prove improvement, we need an evaluation dataset that is:

1. **Frozen** — the same candidate–job pairs, with the same labels, for every experiment.
2. **Human-defined** — relevance is judged with an explicit rubric, not guessed by the model being evaluated.
3. **Hard to game** — it includes near-miss hard negatives, sparse fresh-grad resumes, and keyword traps.
4. **Versioned** — a SHA-256 checksum pins the exact file so nobody can quietly edit it or tune hyperparameters against the final holdout.

This document is the specification. The frozen dataset itself will be committed as `data/golden_eval_set.v1.jsonl` with its checksum and manifest (Section 6).

---

## 2. Target Artifact & Pair Schema

### 2.1 Files produced when the set is built

| File | Purpose |
|------|---------|
| `data/golden_eval_set.v1.jsonl` | Frozen evaluation pairs, one JSON object per line, UTF-8, LF line endings |
| `data/golden_eval_set.v1.sha256` | Lowercase SHA-256 checksum of the JSONL file |
| `data/golden_eval_set.v1.manifest.json` | Counts, label distribution, slice counts, reviewer IDs, freeze date, checksum |
| `docs/week2_task3_golden_eval_set.md` | This rubric and process specification |

### 2.2 Required fields per pair

```json
{
  "pair_id": "golden_v1_0001",
  "candidate_id": "cand_g_0001",
  "job_id": "job_g_0001",
  "role_family": "backend",
  "candidate_profile": "fresh_grad",
  "candidate_years_exp": 0.5,
  "resume_word_count": 98,
  "resume_length_bucket": "short",
  "resume_text": "Computer Science graduate with 0.5 year(s) of experience...",
  "job_title": "Junior Backend Engineer 1",
  "job_description": "We are hiring a Junior Backend Engineer...",
  "job_min_years": 0,
  "job_max_years": 2,
  "hard_negative": true,
  "keyword_trap": false,
  "observed_skills": ["java", "spring-boot", "oracle"],
  "required_skills": ["python", "fastapi", "sql", "pytest"],
  "preferred_skills": ["docker", "postgresql"],
  "gold_label": 0,
  "label_rationale": "Backend Engineer title, but core stack is Java Spring Boot + Oracle with zero Python/FastAPI overlap.",
  "labeler_ids": ["reviewer_a", "reviewer_b"],
  "adjudicated": true,
  "label_version": "v1.0"
}
```

Rules:

- All candidates and jobs are **synthetic**; no real names, emails, phone numbers, universities, or photos.
- `role_family` is one of `ai_ml`, `backend`, `frontend`, `data`.
- `candidate_profile` is one of `fresh_grad`, `experienced`.
- `resume_length_bucket` is one of `short`, `medium`, `long`.
- `resume_text` and `job_description` hold the full synthetic free text used for TF-IDF/embedding similarity; `observed_skills`, `required_skills`, and `preferred_skills` are canonical skill lists.
- `candidate_years_exp`, `job_min_years`, and `job_max_years` drive the experience-alignment component; the title prefix (Junior / mid / Senior) corresponds to the year band.
- `gold_label` is an integer in `{0, 1, 2, 3}`.
- `labeler_ids` records two independent reviewers; `adjudicated` must be `true` before freeze.
- `label_rationale` must cite the rubric boundary that justifies the label (not just "good fit").

---

## 3. Four-Tier Labelling Rubric (0–3)

### 3.1 Core definitions

- **Must-have skills:** the 3–5 skills in the job description that a candidate cannot ramp up on quickly. For a Junior Python/FastAPI role these are Python, FastAPI, SQL, and Pytest.
- **Preferred skills:** bonus skills (e.g., Docker, PostgreSQL, AWS) that never decide a label alone.
- **Applied evidence:** a project, internship, or work bullet that shows the skill was used to build something (for example, "built and deployed a FastAPI REST API with Pytest and PostgreSQL"). A bare keyword in a skills list is weaker than applied evidence.
- **Title is not evidence:** a job title such as "Backend Engineer" or "Python Developer" must never raise a label by itself.

### 3.2 The four labels

| Label | Name | Definition | Concrete example (Junior Python/FastAPI role) |
|-------|------|------------|-----------------------------------------------|
| **3** | Ideal shortlist | Has **all** must-have skills (or all but one nice-to-have) **and** applied evidence for the core language/framework, including at least one deployed or end-to-end REST API project. Missing preferred skills is allowed. | Python, FastAPI, SQL, Pytest, plus a deployed REST API project. |
| **2** | Strong match | Has a **majority of must-haves** (at least 3 of 4) with applied evidence, or misses one must-have that is an easy ramp-up (for example FastAPI after Flask/Django). May learn the remaining must-have quickly. | Python + SQL + Flask/Django project; missing FastAPI but clear backend/API experience. |
| **1** | Adjacent / stretch | Has **1–2 must-haves** or a clearly transferable foundation, but lacks the core stack or lacks applied evidence for building the target deliverables. Worth a stretch interview or upskilling path. | Python data analysis with Pandas/NumPy, but zero backend/API experience. |
| **0** | Hard negative / mismatch | Has **zero or only trivial keyword overlap** with the must-have stack, **or** the core stack is a different technology/domain even though the title looks similar. | "Backend Engineer" title, but stack is Java Spring Boot + Oracle with zero Python. |

### 3.3 Boundary rules (to reach >= 85% exact agreement between reviewers)

1. **Count must-have overlap with applied evidence first.** A must-have counts as met only if the resume shows the skill in a project, internship, or work bullet — not only in a keyword list.
2. **3 vs 2 boundary:** assign **2** unless all must-haves are met and there is applied evidence for the core stack (including an API/backend deliverable). One missing easy-ramp-up must-have drops 3 to 2.
3. **2 vs 1 boundary:** assign **2** only when at least 3 of 4 must-haves are met with applied evidence (or 2 of 3 for jobs with three must-haves). Otherwise assign **1**. "Has the right degree" or "fast learner" is never enough for 2.
4. **1 vs 0 boundary:** assign **1** only when at least one non-trivial skill or adjacent domain is demonstrably present. Similar job title with a different core stack is **0**, not 1.
5. **Title never upgrades a label.** "Senior" or "Lead" in a title cannot compensate for missing core skills.
6. **Keyword traps count as 0 or downgraded evidence.** "Google Sheets" is not Go; "React" is not R; "JavaScript" is not Java; "Scikit-learn" is not a substitute for Python. The matching evidence must show the actual technology.
7. **Sparse fresh-grad resumes:** judge only on what is present. Do not assume unlisted skills. A sparse resume with genuine must-have evidence can be label 2 or 3; a sparse resume with only coursework and no applied evidence caps at 1 unless the project itself is substantial.
8. **Preferred skills never change the tier.** They can only break ties in comments, never move a pair from 1 to 2 or 2 to 3.
9. **Hard-negative rule:** a pair marked `hard_negative = true` must have `gold_label = 0`. If it has meaningful must-have overlap, do not mark it as a hard negative.
10. **Tie-break order:** if two reviewers hesitate between adjacent labels, choose the **lower** label, then escalate to the senior adjudicator.

### 3.4 Worked examples across labels

| Scenario | Required must-haves | Evidence in resume | Label |
|----------|---------------------|--------------------|-------|
| Built and deployed FastAPI service with Pytest + SQL; knows Docker | Python, FastAPI, SQL, Pytest | Project bullets + live URL | 3 |
| Strong Django developer with Python, SQL, Pytest; no FastAPI | Python, FastAPI, SQL, Pytest | Internship shipped Django APIs | 2 |
| Data analyst using Pandas/NumPy for CSV reports | Python, FastAPI, SQL, Pytest | Course projects, no API/backend work | 1 |
| "Backend Engineer" at bank using Java Spring Boot + Oracle | Python, FastAPI, SQL, Pytest | None of the must-haves | 0 |
| Resume says "Google Sheets, good leadership" | Python, FastAPI, SQL, Pytest | No actual skill overlap | 0 |
| Fresh grad: one small FastAPI + SQLite todo API, tests included | Python, FastAPI, SQL, Pytest | GitHub project, no deployed URL | 2 |

### 3.5 Reviewer process and agreement target

- **Calibration:** two reviewers independently label a 15-pair calibration subset, then discuss every disagreement until the boundary rules above are applied consistently.
- **Full pass:** two reviewers independently label all 120 pairs without seeing each other's labels.
- **Agreement metric:** exact-match agreement (same integer label) must be **>= 85%** across the 120 pairs. Report Cohen's kappa as a secondary statistic.
- **Adjudication:** every disagreement is resolved by a senior reviewer; the final label and rationale are recorded. Freeze only when 100% of pairs are adjudicated and agreement meets the threshold.
- **Re-checks:** if a reviewer finds a rubric ambiguity mid-pass, pause, update the rubric in a new spec version, and restart that pass.

---

## 4. Dataset Composition & Hard Negatives

### 4.1 Size and quarantine

- **Total:** 120 candidate–job pairs (target range 100–150). All pairs are new synthetic compositions; none are copied from the Week 1 training data.
- **Unit of evaluation:** one pair = one candidate resume × one job description, with the gold relevance label.
- **Ranking groups:** the 120 pairs are arranged as **12 shared job descriptions × 10 candidates each** (3 jobs per role family, balanced 2×label 3, 3×label 2, 2×label 1, 3×label 0 per job). Metrics such as Precision@5 and NDCG@10 are computed by ranking the 10 candidates for each job, then averaging across the 12 jobs.
- **Pair fields include the scoring inputs:** `resume_text`, `job_description`, `observed_skills`, `required_skills`, `preferred_skills`, `candidate_years_exp`, `job_min_years`, `job_max_years`, and `gold_label`.

### 4.2 Role families (4 families, balanced)

| Role family | Pairs | Share | Hard negatives included |
|-------------|------:|------:|------------------------:|
| AI / ML | 30 | 25% | 8 |
| Backend | 30 | 25% | 8 |
| Frontend | 30 | 25% | 7 |
| Data | 30 | 25% | 7 |
| **Total** | **120** | **100%** | **30** |

### 4.3 Label distribution

| Label | Pairs | Share | Notes |
|-------|------:|------:|-------|
| 3 — Ideal | 24 | 20% | Includes near-perfect matches across all four role families |
| 2 — Strong | 36 | 30% | Includes adjacent-framework ramp-ups |
| 1 — Adjacent | 24 | 20% | Includes career-switchers and fresh-grad stretch cases |
| 0 — Mismatch | 36 | 30% | Contains all 30 hard negatives plus 6 obvious mismatches |
| **Total** | **120** | **100%** | |

### 4.4 Hard negatives (>= 20% requirement)

- **Count:** 30 of 120 pairs = **25%**, exceeding the 20% minimum.
- **Definition:** `hard_negative = true` when the candidate has a **similar job title or adjacent domain** to the target role but the core production stack is the wrong technology, yielding zero or trivial must-have overlap and `gold_label = 0`.
- **Examples by family:**
  - **AI/ML:** "Machine Learning Engineer" title, but only C#/.NET desktop development and Excel; no Python, PyTorch, TensorFlow, or model projects.
  - **Backend:** "Backend Engineer" title, but Java Spring Boot + Oracle; job requires Python + FastAPI + SQL + Pytest.
  - **Frontend:** "Frontend Developer" title, but PHP/WordPress theme work; job requires React + TypeScript + HTML/CSS + testing.
  - **Data:** "Data Analyst" title, but Excel/Tableau dashboards only; job requires Python + SQL + Spark.
- **Keyword-trap subset:** at least **12 pairs** (subset of label 0 or hard negatives) intentionally include misleading strings such as "Google Sheets", "React", "JavaScript", "R", "C#", and "Excel" near unrelated contexts so a naive keyword matcher fails. Mark these with `"keyword_trap": true`; they are scored separately as a slice.
- **Why hard negatives matter:** a keyword bag-of-words matcher will shortlist these candidates because the near-miss words overlap; a good hybrid ranker should push them down and keep them out of top-k.

### 4.5 Fresh-grad and resume-length quotas

| Segment | Definition | Target pairs | Share |
|---------|------------|-------------:|------:|
| Fresh grad (sparse) | `candidate_profile = fresh_grad`; generally <= 150 words, limited or no work experience, small project list | 36 | 30% |
| Experienced | `candidate_profile = experienced`; internship or 1+ years equivalent evidence | 84 | 70% |
| Short resume | <= 120 words | 36 | 30% |
| Medium resume | 121–250 words | 48 | 40% |
| Long resume | > 250 words | 36 | 30% |

Fresh-grad coverage requirement: among the 36 fresh-grad pairs, include at least **6 label-3** and **12 label-2** pairs so the evaluation does not assume that short resumes are automatically weaker. The remaining fresh-grad pairs cover labels 1 and 0.

---

## 5. Evaluation Slices

The following slices must be reported in every evaluation table. A slice is only trusted if it has at least 15 pairs (except small trap subsets, flagged as exploratory).

| Slice | Definition | Planned size | Why we track it |
|-------|------------|-------------:|-----------------|
| **Fresh grad vs experienced** | `candidate_profile` | 36 / 84 | Detect bias against short, sparse fresh-grad resumes |
| **Resume length** | short / medium / long buckets | 36 / 48 / 36 | Check whether verbosity or keyword stuffing inflates rank |
| **Role family** | AI/ML / Backend / Frontend / Data | 30 each | Prove the ranker generalises across domains, not just Python backend |
| **Hard negatives** | `hard_negative = true` vs false | 30 / 90 | Measure false-positive resistance and top-k leakage |
| **Keyword traps** | `keyword_trap = true` (exploratory) | >= 12 | Expose naive keyword matching and validate normalizer effect |
| **Relevance grade** | label 3 / 2 / 1 / 0 | 24 / 36 / 24 / 36 | Check calibration and graded ranking quality, not just binary accuracy |

Recommended headline metrics (computed once per frozen evaluation run):

- **NDCG@10** on graded labels (primary ranking metric).
- **Precision@10**, **Recall@20**, and **MRR** for shortlist quality.
- **Top-10 hard-negative rate** and **keyword-trap leakage rate** (lower is better).
- **Per-slice NDCG@10 and precision@10**, reported alongside the overall numbers.

A ranker is only considered an improvement over the keyword baseline if overall NDCG@10 improves **and** no required slice regresses by more than 5 percentage points without an explicit trade-off note.

---

## 6. Versioning, Freezing & Holdout Protection

### 6.1 Freeze workflow

1. Complete double labelling and adjudication; verify all Section 4 quotas and every `hard_negative = true` pair has `gold_label = 0`.
2. Write the final JSONL in deterministic order sorted by `pair_id`, with UTF-8 encoding and LF line endings.
3. Compute the checksum (choose one):
   - **PowerShell:** `Get-FileHash data/golden_eval_set.v1.jsonl -Algorithm SHA256`
   - **Python:** `python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('data/golden_eval_set.v1.jsonl').read_bytes()).hexdigest())"`
4. Save the 64-character lowercase digest to `data/golden_eval_set.v1.sha256`.
5. Record the same digest plus slice counts, label counts, reviewer IDs, and freeze date in `data/golden_eval_set.v1.manifest.json`.
6. Commit the JSONL, checksum, and manifest in a single commit and tag it `golden-eval-v1.0.0`.
7. After freeze, the v1 files are **read-only in spirit and in review**: any change requires a new version (`v2`) with a new checksum and a changelog entry.

### 6.2 Checksum verification guard

Every evaluation run must verify the checksum before loading labels. A failed check must abort the run.

```python
import hashlib
from pathlib import Path

def verify_golden_set(jsonl_path: str, sha_path: str) -> None:
    expected = Path(sha_path).read_text(encoding="utf-8").strip().split()[0].lower()
    actual = hashlib.sha256(Path(jsonl_path).read_bytes()).hexdigest().lower()
    if actual != expected:
        raise RuntimeError(
            f"Golden set checksum mismatch: expected {expected}, got {actual}. "
            "Refusing to evaluate — the frozen holdout may have been modified."
        )
```

### 6.3 Holdout discipline (no tuning on the test set)

- Separate **tuning/development data** from the frozen golden holdout. Hyperparameters, thresholds, weights, and model selection are chosen using the development set or cross-validation only.
- The frozen 120-pair golden set is opened **only** for final milestone evaluation or explicit checkpoint comparisons. Do not inspect individual pair errors from the holdout to design features or rewrite prompts.
- Lock the configuration before opening the golden set: record model version, code commit, and hyperparameters in the run log.
- Log every golden-set evaluation in `evaluation_runs.jsonl` with: run ID, timestamp, code commit SHA, model version, golden-set SHA-256, configuration hash, overall metrics, and per-slice metrics. Include failed runs.
- Limit evaluation frequency (for example, final evaluation once per model version); repeated peeking turns a holdout into a training set.
- If the golden set is accidentally contaminated or labels must change, **retire v1** and publish a new `golden_eval_set.v2.jsonl` with a new manifest, checksum, and a documented reason; never patch v1 in place.
- Access to the raw JSONL during development is restricted to the evaluation owner; the rest of the team reads only aggregate slice reports until the milestone review.

---

## 7. Acceptance Checklist Before Freeze

- [ ] 120 pairs total (within 100–150), synthetic and PII-free
- [ ] 12 shared jobs × 10 candidates each, so Precision@5 / NDCG@10 are meaningful
- [ ] Four role families with 30 pairs each
- [ ] At least 20% hard negatives (30/120 = 25%)
- [ ] At least 12 keyword-trap pairs marked
- [ ] Fresh-grad sparse resumes >= 30% (36/120) and spread across labels
- [ ] All three resume-length buckets populated
- [ ] Two independent labels per pair, exact agreement >= 85%, 100% adjudicated
- [ ] SHA-256 checksum generated and stored
- [ ] Manifest contains counts, slices, reviewers, checksum, freeze date
- [ ] Version tag `golden-eval-v1.0.0` created
- [ ] Loader verifies checksum before any metric computation
- [ ] Tuning configuration locked and logged before first holdout run
