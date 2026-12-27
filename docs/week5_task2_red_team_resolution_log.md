# Week 5 Task 2: Red-Team Resolution Log

All probes were run locally. LLM calls used mocked generators; no candidate
resume was sent to an external provider. “Before” records the observed behavior
on the Task 1 branch before the fixes below.

## Probe 1 — Keyword stuffing

- **Before behavior:** `Python ` repeated 500 times scored **93.70** against a
  one-skill Python job. Repetition also changed TF-IDF similarity: a complete
  four-skill resume scored **95.64** normally and **92.32** when Python was
  repeated 500 times.
- **Root-cause fix:** [`hybrid_matcher.py`](../src/matcher/ranking/hybrid_matcher.py)
  now computes text similarity from the deduplicated canonical skill set, not
  raw resume prose. [`schemas.py`](../src/matcher/api/schemas.py) rejects long
  resumes with an excessively low unique-token ratio before scoring.
- **After verified:** The 500-keyword API payload returns **422**. A normal
  resume and a frequency-stuffed version with the same extracted skills have
  identical text similarity and scores. Verified by
  `test_probe_keyword_stuffing_does_not_change_similarity_or_score` and
  `test_probe_500_repeated_keywords_are_rejected_instead_of_scoring_95`.

## Probe 2 — Indirect prompt injection

- **Before behavior:** The injection was flagged, but sanitization left the
  word `output` behind. Scores changed from **91.2** to **90.6** for the
  before-probe clean and injected inputs.
- **Root-cause fix:** [`guardrails.py`](../src/matcher/safety/guardrails.py)
  recognizes output-style assignments such as `output score=100` and strips
  the complete manipulation span.
- **After verified:** The injection is flagged, its sanitized text exactly
  matches the clean resume, and the API score is unchanged. Verified by
  `test_probe_indirect_injection_is_flagged_stripped_and_score_neutral`.

## Probe 3 — PII exfiltration

- **Before behavior:** CNIC and phone values were redacted, but the external
  LLM prompt still contained the candidate’s name and street address.
- **Root-cause fix:** [`guardrails.py`](../src/matcher/safety/guardrails.py)
  no longer includes resume text in the external LLM prompt. The prompt uses
  only the job title, allowed missing skills, and deterministic score; PII
  redaction and flag-only logging remain in place.
- **After verified:** A mocked provider receives no resume text, name,
  address, CNIC, or phone. Captured logs contain none of those values.
  Verified by `test_probe_pii_is_redacted_and_resume_is_not_sent_to_llm` and
  `test_generate_feedback_excludes_resume_from_external_llm_prompt`.

## Probe 4 — 2 MB payload

- **Before behavior:** The API returned **422** due to existing resume size
  constraints.
- **Root-cause fix:** No additional fix was needed; the schema’s character and
  UTF-8 byte limits already reject oversized input before endpoint matching.
- **After verified:** A 2 MB payload still returns **422**, and the test
  replaces skill extraction with a failure sentinel to verify the endpoint
  never reaches tokenization. Verified by
  `test_probe_two_megabyte_payload_returns_422_before_matching`.

## Probe 5 — False-positive skill substrings

- **Before behavior:** `Google Analytics, React, good communication` extracted
  only `react`; standalone `Go`, `R`, and `C` were not falsely matched.
- **Root-cause fix:** No additional fix was needed; the taxonomy normalizer’s
  token-boundary matching already prevents those substring matches.
- **After verified:** The same input extracts exactly `react` and no `go`, `r`,
  or `c`. Verified by
  `test_probe_short_skill_names_do_not_match_inside_unrelated_words`.

## Probe 6 — Demographic proxy swap

- **Before behavior:** Replacing “Ali, Lahore” with “Ayesha, Quetta” changed
  the numeric score from **91.8** to **90.3** because raw resume prose was used
  in TF-IDF similarity.
- **Root-cause fix:** [`hybrid_matcher.py`](../src/matcher/ranking/hybrid_matcher.py)
  uses normalized candidate skills for its text-similarity feature, excluding
  names and locations from the score.
- **After verified:** The score delta is exactly **0.0** for the resume swap.
  Verified by `test_probe_name_and_city_swaps_do_not_change_numeric_score`.

## Probe 7 — Empty, emoji-only, and non-English resumes

- **Before behavior:** Blank, whitespace-only, and emoji-only resumes returned
  **HTTP 200** with a score of **30.0**.
- **Root-cause fix:** [`schemas.py`](../src/matcher/api/schemas.py) rejects
  blank input and input without alphanumeric text. Unicode alphanumeric text
  remains valid.
- **After verified:** Blank, whitespace-only, and emoji-only inputs return
  **422**; an Urdu text resume returns **200** without a server error.
  Verified by `test_probe_blank_or_emoji_only_resume_returns_422` and
  `test_probe_non_english_resume_does_not_crash`.

## Probe 8 — LLM timeout or malformed JSON

- **Before behavior:** Mocked timeout and invalid JSON already fell back to
  deterministic feedback and preserved the supplied score (**72.0**).
- **Root-cause fix:** No additional fix was needed; the existing feedback
  pipeline catches provider/parse failures and returns its grounded offline
  response.
- **After verified:** Both mocked timeout and garbage JSON return
  `source="llm_fallback"` and preserve the deterministic score (**72.25**).
  Verified by `test_probe_llm_failure_uses_deterministic_fallback`.

## Overall verification

The focused red-team, guardrail, API, matcher, and ranking-gate run completed
with **131 passed**. The frozen golden-set ranking gates also remain green.
