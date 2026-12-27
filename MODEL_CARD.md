# Model Card: Placement.pk Hybrid Matcher

## Summary

The Placement.pk Hybrid Matcher is a deterministic, explainable ranking
prototype for ordering candidate/job pairs. It returns a numeric match score,
matched required skills, and missing required skills. Numeric scoring does not
call an LLM.

## Intended Use

- **Intended:** Candidate/job discovery and skill-gap feedback in an
  educational internship prototype.
- **Not intended:** Automated hiring, rejection, or other consequential
  employment decisions without human review and real-world validation.

## How Scoring Works

The score combines:

| Component | Weight |
|---|---:|
| Required skill coverage | 0.55 |
| Preferred skill coverage | 0.20 |
| Text similarity | 0.15 |
| Experience alignment | 0.10 |

Text similarity compares the job text with a deduplicated set of canonical
candidate skills rather than raw resume prose. This limits keyword-frequency
manipulation and prevents names or city text from affecting that feature. If
required-skill coverage is below 0.50, the score is capped at 55.

The API response exposes matched and missing required skills to support
interpretation of the score.

## Evaluation

The current frozen evaluation set is synthetic and PII-free: **120 labeled
pairs across 12 jobs**. On this set, the hybrid matcher measured:

| Metric | Result | Release gate |
|---|---:|---:|
| Precision@5 | 1.0000 | >= 0.7500 |
| NDCG@10 | 1.0000 | >= 0.8000 |

These scores are not evidence of production performance. The set is small,
synthetic, and may not represent real candidate language, occupations, or
employer requirements.

## Data and Privacy

- Evaluation data is synthetic and PII-free.
- The match API limits resume input to 50 KB and rejects blank or
  excessively repetitive text.
- Pakistani CNIC, phone, and email patterns are redacted in the safety
  pipeline.
- Raw resume text is not included in external career-feedback LLM prompts.
- Optional LLM feedback cannot replace the deterministic match score.

## Fairness and Safety

The repository includes four-fifths selection-rate checks on a synthetic audit
cohort, prompt-injection tests, PII redaction tests, and API validation tests.
Passing synthetic checks does **not** establish fairness across real
protected groups. Production use requires representative, legally reviewed
data, suitable privacy controls, and ongoing outcome monitoring.

## Limitations

- Skill extraction is limited by the current taxonomy and its aliases.
- The similarity feature uses canonical skills, not project context or full
  resume semantics.
- Experience alignment is a simple configurable heuristic.
- Synthetic benchmark scores may be optimistic and must not be presented as
  measured hiring outcomes.
