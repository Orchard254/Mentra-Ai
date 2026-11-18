# Mentra — result sheet (plain language)

What was verified, lesson by lesson. Each lesson was trained, then tested on
examples it had never seen. A lesson was kept only if it passed its unseen test.

| Stage | What Mentra learned | Unseen test | Result |
|---|---|---:|---|
| K0 PP1 | recognize/match letters | 100% | PASS |
| K0 PP2 | recognize/match letters | 100% | PASS |
| G1 | write a simple sentence | 99.1% | PASS |
| G1 | match letters | 99.5% | PASS |
| G2 | write a short paragraph | 100% | PASS |
| G3 | write a short composition | 97.4% | PASS |
| G4 | write a short SMS message | 100% | PASS |

**Final accepted model:** `mentra-final.pt`, weights `af596a6a…`, lesson `V2/KICD/G4/purposeful`.
**SHA-256:** `e64bf5dfe01b29e2f566b036178aff9a8869fa9f71af322084ca2dfc2d8c474a`

## Honest boundaries
- These are **fixed-format answers** (a specific sentence/message pattern with new words filled in). Mentra generalizes the pattern to words it never saw — that is real learning — but it does not write freely.
- It answers cleanly when the request matches a format it was taught. A request in an unfamiliar format produces a wrong or mixed answer.
- No larger model was used. No broad internet text was used. Training was done locally, one verified lesson at a time.

## What was tried and failed (kept as honest record)
- First/last-character identification: rejected (could not generalize).
- Free-form generation from a bare prompt: messy — the model needs the `Student:` answer cue.
