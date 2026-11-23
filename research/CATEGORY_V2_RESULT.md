# Rebuilt category-relation lesson (v2) — RESULT (2026-11-24)

Pre-registered in `CATEGORY_RELATION_V2_PLAN.md`. Fixed decision rule: ≥2 of 3 seeds pass all
gates → promote; <2 → keep `98cec6c3…`, record negative, STOP the line. No ledger writes during
the run; accepted student protected throughout.

## Result: 1 of 3 seeds pass → KEEP `98cec6c3…`, line CLOSED

Exact plan gates applied (per-class ≥0.95, held-template ≥0.90, retention ≥0.95, letter Δ≤0.40):

| Seed | sealed acc | sealed no-recall | held-template | abstain | letter Δ | Verdict |
|---|---:|---:|---:|---:|---:|:---:|
| 27182 | 0.9958 | 0.9917 | 0.9750 | 0.975 | 0.1655 | **PASS** |
| 16180 | 0.9958 | 0.9917 | 0.9812 | 0.9417 | 0.1390 | FAIL (abstain) |
| 43219 | 0.9958 | 0.9917 | 0.9938 | 0.9250 | 0.0455 | FAIL (abstain) |

Two-hop remains weak and rejection-heavy (yes-recall 0.25–0.33, acc ~0.63–0.65) — unchanged by
the v2 design, as expected (no chain training).

## The v2 redesign DID fix the diagnosed problem
- **Held-template generalization: 0.835–0.873 (v1) → 0.975–0.994 (v2)** across all seeds.
- **Sealed no-recall: ~0.88–0.93 (v1) → 0.9917 (v2)**, balanced minimal pairs eliminated the
  negative-class shortcut. This confirms the diagnosis (template coverage + balanced pairs) and
  validates the literature-backed design changes.
- The remaining failure is NOT the target skill — it is **abstention retention**, which drops on
  2 of 3 seeds.

## Abstention regression is genuine, not a base-rate artifact
Read-only check: the accepted parent `98cec6c3…` scores **0.975** on the exact same abstention
exam (`rg.abstain_exam_rows(NOUNS, 60, 'development', 'cat_uae', 707)`, n=120). Child scores
0.9417/0.925 are therefore real regressions. Likely cause (hypothesis): the much larger category
training set (~3900 paired rows) crowded abstention out of the rehearsal mix despite full
rehearsal being retained — consistent with the literature that new-task learning can interfere
with old skills at high new-skill ratios. Agent/patient/twofact/facts retention stayed at 1.000.

## Decision executed (fixed rule, not rationalized after results)
- 1 of 3 pass (< 2) → **no promotion**. Ledger remains `V2/comprehension/uncertainty-repair`
  (`98cec6c3…`), SHA verified.
- v2 checkpoints preserved at `output/category-relation-v2/seed-*` as research evidence only.
- No gate widened, no seed cherry-picked, no negative erased.

## What this means / next
- The first-hop relation CAN be taught robustly with the right data design — a real research
  advance over v1. But adding it to this student, at this scale, costs abstention retention on
  most seeds. The trade-off is now precise and measured.
- Per the pre-registered rule, this line is CLOSED. Any future attempt would need to protect
  abstention explicitly (e.g. restore its rehearsal weight or a dedicated guard) with a fresh
  pre-registration and owner direction — not started here.
- Two-hop chaining is still not demonstrated (rejection-heavy), so the original objective's
  compositional goal remains unmet.
