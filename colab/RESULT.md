# Mentra — result sheet (plain language)

What was verified, lesson by lesson. Each lesson was trained, then tested on
examples it had never seen. A lesson was kept only if it passed its unseen test.

## Final accepted student

`mentra-final.pt` — lesson `V2/KICD/consolidation/all-lessons`, weights `268e2418…`.
File SHA-256: `56b8f9d58d0c29061f237dd0388f6128012d67e63074dc0722238476c0da3b0a`.
Stable weight digest: `54e7b40c98b89f3ca920e0a76f9716415ea34a47cca8568ab7eff4c4a74ebc19`.

| Stage | What Mentra learned | Unseen test on the final model | Result |
|---|---|---:|---|
| G1 | write a simple sentence | 100% | PASS |
| G2 | write a short paragraph | 100% | PASS |
| G3 | write a short composition | 97.4% | PASS |
| G4 | write a short SMS message | 100% | PASS |

Before consolidation, the final G4-only model scored **0% / 0% / 0% / 100%** on
those same four exams: the last lesson had overridden the earlier formats.
Consolidation restored them in one student, verified on unseen examples.

## Honest boundaries

- These are **fixed-format answers** (a specific sentence/message pattern with new words filled in). Mentra generalizes the pattern to words it never saw — that is real learning — but it does not write freely.
- It answers cleanly when the request matches a format it was taught. A request in an unfamiliar format produces a wrong or mixed answer.
- **Retention cost:** teaching all four formats together raised the early-letter development loss from 1.04 to 1.54. The owner authorized a bounded retention tolerance of +0.60 for consolidation lessons only (normal lessons keep +0.25). This regression is recorded in the acceptance ledger, not hidden.
- No larger model was used. No broad internet text was used. Training was done locally, one verified lesson at a time.

## What was tried and failed (kept as honest record)

- First/last-character identification: rejected (could not generalize).
- Free-form generation from a bare prompt: messy — the model needs the `Student:` answer cue.
- Several consolidation candidates failed the unchanged +0.25 retention gate; each was rejected by the ledger and the accepted model was preserved.
