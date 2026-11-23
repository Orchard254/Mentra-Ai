# Category-relation promotion — governance record (2026-11-23)

Read-only verification of the promotion that replaced the accepted student with
`V2/comprehension/category-relation` (`256c1a510112…`). The measured numbers are REAL and were
independently reproduced (see `CATEGORY_RELATION_RESULT.md` §3b). This file records discrepancies
between the pre-registered plan and what was executed/promoted. No ledger rollback performed —
that needs an owner decision.

## Confirmed discrepancies (evidence)
1. **Held-out template gate.** `CATEGORY_RELATION_PLAN.md` §4: accuracy ≥ **0.90**. Measured
   **0.8734** → below gate. `CATEGORY_RELATION_RESULT.md` originally listed the gate as ≥0.850;
   corrected to note the mismatch (the plan was not amended).
2. **Per-class recall gate.** Plan §4: sealed exam accuracy ≥ 0.95 AND yes-recall ≥ 0.95 AND
   no-recall ≥ 0.95. Measured no-recall **0.9273** → below gate. `category_relation_lesson.py:442-443`
   checks ≥ 0.90, not ≥ 0.95.
3. **Seed robustness gate.** Plan §4: pass on ≥ **2 of 3** seeds. Only **one** seed (`31415`)
   exists in `output/category-relation/` (plus a smoke dir). Gate not demonstrated.
4. **Promotion hardening.** `scripts/promote_category_checkpoint.py:54` writes `"passed": True`
   unconditionally; it does not re-check the gates. (The lesson script did compute
   `passed_overall`, but with the ≥0.90 recall threshold, not the plan's ≥0.95.)
5. **Weights SHA typo.** Result doc and `V2_LEARNING_REPORT.md` carried a wrong suffix
   (`…b36d337f7a…`); corrected to the ledger/checkpoint value `…b36d9ab7b47…`.
6. **Two-hop interpretation.** Headline 0.632 = +0.076 over constant-`no` (0.557); yes-recall
   0.2766. Partial (rejection-heavy) transfer, not demonstrated positive chaining. Wording
   corrected in the result doc.

## What is NOT in question
- Checkpoint file SHA matches the ledger; lineage parent is the previously accepted
  `98cec6c3…`; retention numbers (letter loss delta +0.0074) are as reported.
- The category-membership skill on held-out nonce words (0.9573) is a genuine measured gain.

## RESOLVED (2026-11-23): 0 of 3 seeds pass → ledger rolled back
Owner delegated the decision ("your call"). Chosen path = complete the pre-registered ≥2-of-3
seed test (`CATEGORY_SEED_CONFIRMATION_PLAN.md`). Result (`CATEGORY_SEED_CONFIRMATION_RESULT.md`):
all three seeds FAIL the plan's exact gates → fixed decision rule triggered → ledger `accepted.json`
restored atomically to the canonical parent `98cec6c3…` (`decision-08459177…`), verified via
`accepted()`. Category-relation checkpoints preserved as research evidence, not accepted weights.
No gate widened, no negative erased. Accepted student is `V2/comprehension/uncertainty-repair`
(`98cec6c3…`) again. The §1 discrepancies above remain as the historical record of what occurred.
