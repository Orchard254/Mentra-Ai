# Authorized pathway scan — result (2026-11-27)

Preregistration and amendments: [`BINDING_PATHWAY_SCAN_PLAN.md`](BINDING_PATHWAY_SCAN_PLAN.md).
Raw immutable artifact: [`BINDING_PATHWAY_SCAN_EVAL_RESULTS.json`](BINDING_PATHWAY_SCAN_EVAL_RESULTS.json)
(copied from `output/binding-pathway-scan/20261127T121948Z-0c1a5bce586c/result.json`).
Accepted `c91a3c2d…` loaded read-only with verified file and weights SHA; no training, promotion,
architecture or threshold change.

## Preflight

The enforced gate passed. 60 receipt-verified contrasting pairs were built (different subjects and
chains, `yes` vs `no` answers). All six required passage roles had 5/5 sampled pairs with
`min_abs_diff > 1e-6` at every layer (e.g. L3 passage subject 5.1085, superfamily 0.6540).
Query-group spans were unequal and were reported unavailable (`n=0`), as preregistered.

## Result by role and layer

Flip rate = donor-answer transfers / baseline-correct pairs. Sham and unrelated-donor control rates
were **0.000 at every measured role and layer**; malformed counts were 0.

| Role | L0 | L1 | L2 | L3 |
|---|---:|---:|---:|---:|
| passage_subject | 0/60 | 0/60 | 0/60 | 0/60 |
| category_b_introduction | 0/60 | 0/60 | 0/60 | 0/60 |
| category_b_relation_subject | 0/60 | 0/60 | 0/60 | 0/60 |
| category_c_relation_object | 0/60 | 0/60 | 0/60 | 0/60 |
| category_c_third_fact_subject | 0/60 | 0/60 | 0/60 | 0/60 |
| passage_superfamily | 0/60 | 0/60 | 0/60 | 0/60 |
| query_subject | 0/57 | 0/57 | 0/57 | 0/57 |
| query_group | unavailable | unavailable | unavailable | unavailable |
| **final_prompt_token** | 0/60 | **14/60 (0.2333)** | **60/60 (1.0)** | **60/60 (1.0)** |

Named candidate causal positions: `L1:final_prompt_token`, `L2:final_prompt_token`,
`L3:final_prompt_token`. Query-subject rows had `N_valid = 57` (3 pairs skipped for unequal spans).

## Interpretation — deliberately narrow

This is a **pathway map**, not proof of a subject-to-chain representation. The only positions where
activation transfer changed the answer were the final prompt token at L1–L3 — the answer-side
position already known to carry answer-polarity information. Patching any passage role with a real,
verified activation contrast produced **zero** answer transfers at every block, even though the
donor and recipient differed in subject and chain.

A positive result here identifies a position whose activation can causally influence the answer; it
does **not** isolate subject-to-chain knowledge, because the redesigned pairs differ in several
properties simultaneously and preregistration records that limitation. A zero result at passage
roles means no transfer was detected through those positions under this intervention; it does not
prove the relation is absent from the network. No learning capability is claimed.

## Integrity

- Preflight gate enforced and passed before any scan measurement; gate thresholds unchanged.
- Checkpoint file SHA `9595fb7f…` and loaded weights `c91a3c2d…` verified after the run.
- Full suite 379 passed; focused pathway tests 14 passed; no hosted CI claim.
- No training, no promotion, no gate change; accepted student frozen.
