# V2 research status — active vs closed (2026-11-23)

Pointer document for the current V2 track. The historical [`INDEX.md`](INDEX.md) and the frozen
archive remain the immutable source of truth for pre-rebuild research; this file only indexes
**new** V2 records and marks which lines are closed so they no longer occupy active planning.

## Accepted student (active lineage, protected)
- Lesson `V2/comprehension/uncertainty-repair`, weights `98cec6c31fe8…`.
- Authoritative record: `output/academy/ledger` (verified SHA at last check).
- Consolidated evidence: [`V2_LEARNING_REPORT.md`](V2_LEARNING_REPORT.md).

## Closed research lines — recorded, do not re-run
| Line | Record | Verdict |
|---|---|---|
| Novel-token emission generalization (14 avenues) | [`FINAL_SYNTHESIS.md`](FINAL_SYNTHESIS.md) | Unmet; measured output-vocabulary boundary. Owner chose Option A (scope refinement). |
| Output-vocabulary boundary / capability map | [`VOCAB_GENERALIZATION_MAP.md`](VOCAB_GENERALIZATION_MAP.md) | Closed-set generalization works; novel-answer emission scores 0.00. |
| Data-flow / fault localization | [`DATA_FLOW_TRACE.md`](DATA_FLOW_TRACE.md) | Failure localized to tied-head argmax at final position. |
| Copy/pointer, head-untying, tokenizer, scaling, decoding, scheduling, error-drill negatives | [`role-probe/EMISSION_CEILING.md`](role-probe/EMISSION_CEILING.md), [`CAPACITY_TEST_RESULT.md`](CAPACITY_TEST_RESULT.md) | All rejected with numbers. |
| Lookahead auxiliary objective (3 budgets × 3 seeds × 2 λ) | [`LOOKAHEAD_FOLLOWUP_PLAN.md`](LOOKAHEAD_FOLLOWUP_PLAN.md), [`LOOKAHEAD_RESULT.md`](LOOKAHEAD_RESULT.md) | CLOSED: robust directional effect but never cleared the fixed 0.85 bar; no in-lineage run. |
| Layerwise persistence mechanism | [`LOOKAHEAD_FOLLOWUP_PLAN.md`](LOOKAHEAD_FOLLOWUP_PLAN.md) Part 1 | Validated finding (shuffle-controlled, held words): plan decays in baseline, persists under aux. Research finding only, not a capability gain. |
| Coordination discriminator | [`COORDINATION_DISCRIMINATOR.md`](COORDINATION_DISCRIMINATOR.md) | Supports interpretation; preserved with original scope. |

## Governance
- **Do not re-run** the 14 failed avenues or tune the closed lookahead line (no post-hoc λ/steps/data changes).
- **Do not widen** any gate; fixed bars stand as pre-registered.
- Accepted student `98cec6c3…` stays protected; no new lineage without explicit owner direction.
- Next bounded lesson is pre-registered in [`MULTIFACT_VERIFICATION_PLAN.md`](MULTIFACT_VERIFICATION_PLAN.md) — **not yet run**.
