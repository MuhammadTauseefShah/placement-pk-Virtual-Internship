# Changelog

## v1.0.0 — release pending

This entry describes the release candidate. The GitHub tag and release are
not published until the release changes are merged to `main`.

### Added

- Deterministic hybrid candidate/job scoring with explainable matched and
  missing required skills.
- Frozen golden-set ranking gates for Precision@5 and NDCG@10.
- Four-fifths synthetic fairness audit and behavioral regression tests.
- FastAPI match and health endpoints with request validation.
- Red-team protections for repeated keywords, prompt injection, PII exposure,
  demographic text effects, and empty resume inputs.

### Security and privacy

- Reject oversized, blank, emoji-only, and excessively repetitive resume
  submissions.
- Sanitize prompt-injection text before matching and omit raw resumes from
  external career-feedback prompts.
- Preserve deterministic scores when optional LLM feedback fails or returns
  malformed output.
