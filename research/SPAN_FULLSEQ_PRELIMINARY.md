# Full-sequence cosine span match — PRELIMINARY, not accepted (2026-11-24)

Pre-registered next step in `SPAN_LOCATION_COSINE_RESULT.md`: score each candidate start by the
mean cosine of the WHOLE target token sequence against the passage window, using the frozen base's
token embeddings. Byte-only held words, scratch only, `c91a3c2d…` protected.

## Preliminary numbers (NOT accepted as a result)
| Seed | start accuracy | held exact | constant-position control |
|---|---:|---:|---:|
| 4321 | 1.000 | 1.000 | 0.205 |
| 777 | 1.000 | 1.000 | 0.205 |
| 999 | 1.000 | 1.000 | 0.205 |

Start/exact 1.0 on all seeds; the control 0.205 equals the measured base rate of targets at passage
position 0 (0.212 over 600 items) — so it is not evidence of a shortcut, but it exceeds the
pre-registered <0.20 bar by one item. Per the rules I do NOT widen the gate to claim a pass.

## Why this is NOT yet a valid result (review-aligned)
The review requires controls my test lacks:
1. **Repeated target tokens** — my words were distinct, so duplicate-token ambiguity (the cause of
   the earlier failure) was not stressed.
2. **Different surrounding contexts** — fixed 4-word passages; the same word in varied contexts was
   not tested.
3. **Variable target lengths** — only 2–6 byte tokens; not systematically varied per condition.
4. **Shuffled control** — a real null: shuffle passage tokens while preserving length distribution;
   if matching still succeeds, it exploited position/count, not content.

A perfect score on an easy, narrow test "works in the machine" but may still be the wrong idea
(Rule 1). Do not promote or integrate until the controlled version passes.

## Next (pre-registered, NOT run)
Rebuild the exam with: duplicate target tokens present as distractors; each target appears in ≥3
different surrounding word sets; lengths {2,3,4,5,6} balanced; and a shuffled-passage null control.
Keep the fixed bar: start ≥0.95, held exact ≥0.95, shuffled control <0.20, 3 seeds. Only then, if
all pass, treat unmarked-span location as demonstrated and design an adapter pathway. Accepted
student stays untouched.
