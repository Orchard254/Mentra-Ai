# Pre-registered lesson: two-hop relational chaining (2026-11-24)

Status: **pre-registered, NOT RUN.** Owner granted full autonomous authority and Colab GPU if
local CPU is too slow. Accepted student = `V2/comprehension/category-relation` (`5093732c…`),
which already learned the category relation robustly. This lesson targets the still-unmet
compositional goal: combining two facts (`A is a young B; B is a C ⇒ A is a C`).

## Evidence informing the design
- `CATEGORY_V3_RESULT.md`: category relation is now robust (held-template 0.94–0.96, per-class
  ≥0.983) using balanced minimal pairs + same-family hard negatives + cover-balanced templates +
  frozen exam + 3000 abstain rows + full rehearsal. Reuse this exact recipe.
- `CATEGORY_V2_RESULT.md`: two-hop was rejection-heavy (no-recall high, yes-recall 0.18–0.45)
  when evaluated zero-shot — the model rejects false claims but cannot derive positive chains.
  So this lesson must TRAIN on positive chains with balanced yes/no, not just probe.
- Literature: transitive inference needs chain examples abundant relative to atomic facts
  (grokking φ threshold); auxiliary structured targets and diverse phrasing help.
- Review H3: the "no" case (two siblings under B) is harder than a transitive "yes"; report
  yes-recall and no-recall separately.

## Task format
Passage: `{A} is a young {B}. The {B} is a {C}.`  Question: `Is {A} a {Q}?`
- YES (positive chain): Q = C (the category that B belongs to) → `yes.`
- NO (hard negative, minimal pair): Q = D, a same-superfamily distractor category (≠ C) → `no.`
  Identical passage, only the queried category changes — breaks the lexical shortcut.
- Broken-chain negative (secondary exam): second fact about a DIFFERENT parent D, so A's parent
  B is unlinked → `no.` (tests genuine chain tracking, not category mentioning).

## Design choices (evidence-backed)
1. **Balanced minimal pairs**: every chain yields a yes row (Q=C) and a no row (Q=D, same-family).
2. **Same-family hard negatives**: D from same super-family as C (animals/plants/artifacts).
3. **Cover-balanced templates**: 3 trained chain phrasings used equally; 2 held-out phrasings.
4. **Disjoint nonce entities** across train/dev/sealed; **frozen exam seed** for all training seeds.
5. **Full rehearsal + 3000 abstain rows** (the v3 fix that prevented abstention regression).
6. **Chain-heavy**: ~4000 chain pairs (~8000 rows) so inferred:atomic ratio is high.
7. **No architecture/scale/lineage change**; continues from `5093732c…`.

## FIXED gates (pre-registered, before running)
| Gate | Threshold |
|---|---|
| Two-hop sealed exam (frozen, unseen nonce) | exact ≥ 0.95 AND yes-recall ≥ 0.95 AND no-recall ≥ 0.95 |
| Held-out chain template exam | exact ≥ 0.90 |
| Broken-chain exam (secondary) | exact ≥ 0.90 |
| Termination (all exams) | 1.000 |
| Retention: category / agent / patient / twofact / abstain / facts | each ≥ 0.95 |
| Letter loss delta | ≤ +0.40 |
| Parent weights | == `5093732c…` (current accepted) |
| Seed robustness | ≥ 2 of 3 seeds (27182, 16180, 43219) pass ALL gates |

## Decision rule (fixed now)
- ≥2 of 3 pass → promote best passing seed via canonical ledger (re-verify gates from results).
- <2 of 3 pass → keep `5093732c…`, record negative, do not widen gates or cherry-pick.

## Cost / execution
~3 × 39 min = ~117 min local CPU. Owner authorized autonomous running; Colab GPU available if
local is too slow (handoff needs refresh to `5093732c…`). Cheap smoke test + pre-flight first.
No hosted CI. Accepted student protected; `--no-ledger` until final decision.
