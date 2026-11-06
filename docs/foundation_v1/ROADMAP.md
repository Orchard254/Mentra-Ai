# Foundation V1 — Roadmap and Fixed Skill Ladder

| Order | Skill | Family | Target law | Minimum payload evidence |
|---:|---|---|---|---:|
| 1 | S01 | periodic | Repeat-2, distinct symbol pair | 4 |
| 2 | S02 | modular_recurrence | Two-back modular sum (a+b)%12 | 6 |
| 3 | S03 | periodic | Repeat-3, distinct triple | 6 |
| 4 | S04 | modular_recurrence | Two-back modular difference (a-b)%12 | 6 |
| 5 | S05 | periodic | Repeat-4, distinct tuple | 8 |
| 6 | S06 | modular_recurrence | Two-back (a+2b)%12 | 6 |
| 7 | S07 | periodic | Repeat-5, distinct tuple | 10 |
| 8 | S08 | modular_recurrence | Two-back (2a+b)%12 | 6 |
| 9 | S09 | periodic | Repeat-6, distinct tuple | 12 |
| 10 | S10 | modular_recurrence | Two-back (a+2b+1)%12 | 6 |

The first **five** are the primary claim chain and already include both families. S06–S10 extend to ten skills and cannot be used as a substitute for any missing primary gate. This ordering is a hypothesis about difficulty, not an empirical ranking; hard binary recurrences may require much more work than nearby periodic rules. Exactly these skill definitions and order are in the frozen JSON.

**Gate 0 — This job:** commit docs and numeric protocol; add a runnable harness; run no-optimizer structural self-tests, including injected forgetting, censoring and cost accounting; stop at `AWAITING_OWNER_BASELINE_APPROVAL`. No benchmark numbers may be inferred from mock test scores.

**Gate 1 — Later, only after owner approval:** naive continuous full-model sequential baseline with independent same-architecture scratch cost comparators, development seeds only; after each stage retest all earlier tasks. Report per-seed and aggregate results, long-length T2, retention and resource/time ratios, including failures/censors. Return to owner for decision.

**Gate 2 — Later, separately authorized:** replay-only; pre-register replay budget and matched controls before training; go/no-go on forgetting and cost without redefining baseline.

**Gate 3 — Later, separately authorized:** frozen base plus small per-skill add-ons; keep same base architecture; account for added slots, storage and up-front cost; go/no-go.

**Gate 4 — Only if authorized:** combinations of successful individual mechanisms, no premature joint confounding.

**Gate 5 — Fresh confirmation:** only after mechanism selection and fully frozen designs; use seeds 4801–4810 once, with the prespecified synthetic-chain breakthrough rubric. Do not call repeated development re-runs independent replication. One-time pretraining counts fully in cumulative costs.
