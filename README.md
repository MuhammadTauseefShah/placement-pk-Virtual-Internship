# Resume Matcher AI — placement.pk Virtual Internship

> **Week 1 Deliverable:** Deterministic synthetic data generator for 300 candidates, 60 jobs, 1,200 applications.

## 🚀 Quickstart (3 Steps)

```bash
# 1. Create & activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Run tests — proves deterministic reproducibility
pytest -q
```

**Expected output:**
```
tests/test_data_gen.py ...                                    [100%]
3 passed in 0.42s
```

---

## 📊 Sample Generated Data

After running `generate_dataset(seed=42)`, `data/synthetic/` contains:

| File | Records | Description |
|------|---------|-------------|
| `candidates.jsonl` | 300 | `candidate_id`, `city`, `years_exp`, `raw_skills`, `resume_text` |
| `jobs.jsonl` | 60 | `job_id`, `title`, `required_skills`, `preferred_skills`, `created_at` |
| `applications.jsonl` | 1,200 | `candidate_id`, `job_id`, `applied_at`, `shortlisted` (0/1) |

**Realistic messiness included:**
- Mixed casing: `"Python"`, `"python "`, `"PYTHON"`
- Aliases: `"Node.js"` ↔ `"NodeJS"` ↔ `"nodejs"`
- Fresh grads: ~20% with `years_exp=0` and sparse skills
- 6-month timestamp span (Jan–Jun 2025)

---

## 🧪 Reproducibility Guarantee

```python
# This test PASSES — same seed = byte-identical output
run1 = generate_dataset(seed=42)
run2 = generate_dataset(seed=42)
assert run1 == run2  # True on any machine, any OS
```

Run the proof:
```bash
pytest tests/test_data_gen.py::test_deterministic_generation -v
```

---

## 📁 Project Structure

```
resume-matcher-ai/
├── src/matcher/
│   ├── __init__.py
│   ├── data_gen.py           # ← Week 1: Synthetic data generator
│   ├── taxonomy/             # Week 2: Skill normalizer
│   ├── ranking/              # Week 3: Hybrid matcher
│   ├── safety/               # Week 4: Fairness & guardrails
│   └── api/                  # Week 3: FastAPI routes
├── tests/
│   └── test_data_gen.py      # ← Proves determinism
├── data/synthetic/           # Generated JSONL (gitignored)
├── requirements.txt          # Pinned versions
├── .env.example              # Placeholder config (no secrets)
├── .gitignore                # Excludes venv, cache, synthetic data
└── README.md                 # This file
```

---

## 🔧 Development

### Generate Data Manually
```python
from src.matcher.data_gen import generate_dataset

data = generate_dataset(seed=42)
print(f"Candidates: {len(data['candidates'])}")
print(f"Jobs: {len(data['jobs'])}")
print(f"Applications: {len(data['applications'])}")
```

### Run Full Test Suite with Coverage
```bash
pytest --cov=src/matcher --cov-report=term-missing
```

---

## 📋 Week 1 Acceptance Criteria

- [x] **Deterministic**: `seed=42` → identical output across runs/machines
- [x] **Schema**: 300 candidates / 60 jobs / 1,200 applications
- [x] **Messiness**: Mixed casing, aliases, fresh grads, 6-month timestamps
- [x] **Packaging**: `src/` layout, pinned deps, `.gitignore`, no secrets
- [x] **Tests**: `test_deterministic_generation` + schema validation
- [x] **Docs**: 3-step README, sample output counts

---

## 📄 License

Educational use — placement.pk Virtual Internship 2025