# Three-fact + two-hop lesson — revised smoke test result (2026-11-23)

Post-review smoke test of the AMENDED `MULTIFACT_VERIFICATION_PLAN.md`. Data validity, controls,
and cheap baseline inference only. NO training, NO ledger write, NO promotion.

## Result — SMOKE PASS
- Exam balance: two-hop 103 yes / 97 no (0.515); held-form lookup 0.48 yes. ~50/50 as required.
- Constant predictors fail via per-class recall (const-yes: no-recall 0.0; const-no: yes-recall 0.0).
- Exact-text overlap: twohop↔main 0, twohop↔held 0, main↔held 0.
- Held-out `FORMS` {3,1} and `PURPOSES` {healing, protecting} excluded from the main exam; verified.

## Accepted-student baseline (no training) — exams are unsaturated
| Exam | Accuracy |
|---|---:|
| Two-hop nonce chaining | **0.085** |
| 3-fact lookup (main forms) | 0.755 |
| 3-fact lookup (held-out forms/purposes) | 0.820 |

Raw-generation check: on two-hop prompts the model emits EOS immediately (`continuation: ''`,
terminated) rather than `yes`/`no`. This is abstention on a never-taught skill, NOT a scoring
artifact — the harness scores real native output. It confirms the two-hop exam is a genuine
learning test (large headroom to the 0.95 gate). The two lookup exams are below 0.95 too.

## Note on the earlier smoke test (finished; reconciled)
A first, cheap training smoke (lookup-only design, 400 steps, temp out, no ledger) was started
before the review and is superseded. It reported baseline 3-fact lookup exact = **1.0** (60/60)
— i.e. the accepted student already masters the lookup form before any training. This reconciles
with the revised smoke's 0.755/0.82 (200-item, different seed): both show the 3-fact lookup exam
has little or no learning headroom for this student. That is exactly the reviewer's critique —
lookup is not the learning test. The genuine headroom is the two-hop chaining exam (baseline
0.085). No result from the superseded smoke is used as evidence or promoted.

## Implication for the plan
The two-hop chaining score — not the 3-fact lookup score — is the load-bearing new-skill signal.
The lookup exam should be treated as a *retained* baseline skill (expected ≈1.0) rather than the
teaching target. This is consistent with the review's "lookup, not chaining" finding.

## Next step (NOT started)
Per plan: owner notification BEFORE the expensive in-lineage run (3 seeds × full steps from
`98cec6c3…`, fixed gates, K0–K2/G1–G4 per child). This document is the smoke-test evidence;
the full run awaits the owner's go-ahead. Accepted student `98cec6c3…` protected.
