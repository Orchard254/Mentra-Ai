# Category-relation seed confirmation — RESULT (2026-11-23)

Pre-registered in `CATEGORY_SEED_CONFIRMATION_PLAN.md`. Decision rule fixed before the run:
≥2 of 3 seeds pass the plan's EXACT gates → keep; <2 → roll ledger back to `98cec6c3…`.

## Result: 0 of 3 seeds pass → LEDGER ROLLED BACK
Exact plan gates applied via `check_plan_gates.py` (the lesson script's own gates are weaker):

| Seed | Outcome | Failing gates (plan §4) |
|---|---|---|
| 31415 (original) | FAIL | sealed no-recall 0.9273 < 0.95; held-template 0.8734 < 0.90 |
| 27182 (new) | FAIL | sealed exact < 0.95; sealed no-recall 0.8776; held-template 0.8800 |
| 16180 (new) | FAIL | sealed exact < 0.95; sealed no-recall 0.8788; held-template 0.8481; abstention 0.925 < 0.95 |

All three seeds fail per-class recall and held-template generalization. Seed 31415's promotion
was invalid. The two new seeds were trained from the EXPLICIT canonical parent `98cec6c3…`
(`--parent-checkpoint ... --no-ledger`), so the comparison is valid.

## Action taken (per fixed decision rule)
- Ledger `accepted.json` restored atomically, under `ledger_lock`, to the canonical parent
  record `decision-084591778e5eeee…`. Verified with `accepted()`:
  - lesson `V2/comprehension/uncertainty-repair`, weights `98cec6c31fe8…`, digest `08459177…`.
  - checkpoint SHA, weights SHA and record digest all verified before writing.
- The category-relation checkpoints (`output/category-relation/seed-*`) are PRESERVED as research
  evidence, not accepted weights. No checkpoint deleted.
- No gate widened, no exam/seed cherry-picked, no negative erased.

## What this means scientifically
- The category-relation lesson shows a real but FRAGILE gain: seed 31415 reached 0.9573 sealed
  accuracy on unseen nonce words, but the per-class and held-template gates fail, and two
  independent seeds do not reproduce even the aggregate ≥0.95. This is exactly the seed-spread
  fragility the reviewer warned about; the archive's cautionary transfer/memorization findings
  are consistent.
- The two-hop "transfer" claim does not survive either — it was already rejection-heavy
  (yes-recall 0.2776, only +0.076 over constant-no) and needs a multi-seed check before any claim.
- Accepted student is back to the verified `98cec6c3…`; Option A (honest closed-set scope)
  remains the governing decision. No new lineage, no promotion.

## Honest status
- Root-cause diagnosis (first-hop "is a" relation gap) STILL STANDS — it was confirmed by the
  re-score, and the failure here is that the lesson to fix it is not robust, not that the
  diagnosis was wrong.
- Next justified step would require a different, more robust way to teach the relation with
  per-class and template generalization across seeds — new pre-registration + owner direction.
  Not started.
