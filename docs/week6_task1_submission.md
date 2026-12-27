# Week 6 Task 1 — Release and Demo Submission

## Status

This is the submission draft for the release-candidate PR. The GitHub release
and hosted demo are **pending**; neither link is fabricated.

- **Branch:** `feat/week6-task1-release-demo`
- **Release tag:** `v1.0.0` — pending merge to clean `main`
- **GitHub Release URL:** Pending publication
- **Hosted 3–5 minute demo URL:** Pending recording/upload to Loom, YouTube,
  or Drive

## Verified Highlights

- Frozen synthetic benchmark: **120 pairs / 12 jobs**, Precision@5 **1.0000**,
  NDCG@10 **1.0000**.
- Full suite: **221 passed**; 90 dependency deprecation warnings.
- Fairness, guardrail, API contract, and red-team tests are included.
- Raw resume content is excluded from external LLM feedback prompts.
- The API returns matched/missing skills and rejects invalid or abusive
  resume payloads.
- Live local Swagger checks: `/healthz` returned `200` (`hybrid-v1.0`); a
  backend resume scored **71.3** with all five required skills matched, while
  an unrelated retail resume scored **10** with all five skills missing.
- Local sanitizer check detected both prompt-injection flags and replaced the
  CNIC and phone number with `[REDACTED_CNIC]` and `[REDACTED_PHONE]`.

## Release Checklist

- [x] README benchmark table and local API instructions updated.
- [x] Model card created.
- [x] Changelog prepared for v1.0.0.
- [x] Full pytest suite verified.
- [ ] Merge release-candidate PR and prerequisites to `main`.
- [ ] Create annotated `v1.0.0` tag on the clean `main` commit.
- [ ] Publish GitHub Release and add its URL above.
- [ ] Record and upload the 3–5 minute demo; add its URL above and to README.
- [ ] Confirm the release commit contains no secrets.

## Demo Walkthrough Outline (3–5 Minutes)

1. **Tests:** Run `pytest -v`; highlight the golden NDCG gate, fairness audit,
   guardrails, and API tests.
2. **API docs:** Open `/docs`; submit a strong match and show its matched
   skills (local check: score 71.3, no required skills missing).
3. **Low match:** Submit a resume missing required skills and show the lower
   score plus the missing-skill list (local check: score 10, all five missing).
4. **Safety:** Run `prepare_safe_input` against the prompt-injection, CNIC,
   and phone example; show the instruction removed and identifiers redacted.
   The local verified output redacted both identifiers and flagged
   `instruction_override` and `score_manipulation`.
5. **Close:** Show benchmark results and explain that the evaluation cohort is
   synthetic.

## Work Area Summary Draft

- Added a release README benchmark table, model card, and v1.0.0 changelog.
- Verified all 221 tests pass and the synthetic golden-set gates exceed their
  thresholds.
- Demonstrated API matching, missing-skill explanations, and resume safety
  behavior locally.
- Release tag and external video link will be added after PR merge and demo
  publication.
