# Two-hop relational chaining — PROMOTED (2026-11-24)

Pre-registered in `TWO_HOP_LESSON_V1_PLAN.md`. Continued from the accepted category-relation
student `5093732c…`. Taught transitive chains with balanced minimal pairs, same-family hard
negatives, cover-balanced templates, broken-chain training, frozen exam, full rehearsal + 3000
abstain rows. No architecture/scale/lineage change.

## Result: 3 of 3 seeds pass all fixed gates → PROMOTED
| Seed | sealed (yes/no) | held-template | broken-chain | abstain | category | Verdict |
|---|---|---|---|---|---|---|
| 27182 | 0.9958 (0.9917/1.0) | 0.9437 | 0.975 | 1.000 | 1.000 | PASS |
| 16180 | 1.000 (1.0/1.0) | 0.9875 | 1.000 | 0.9917 | 0.9875 | PASS |
| 43219 | 1.000 (1.0/1.0) | 0.9938 | 1.000 | 1.000 | 0.9938 | PASS (promoted) |

New accepted student (promoted via canonical `record_decision`, gates re-verified from results):
- Lesson `V2/comprehension/two-hop-chaining`
- Weights `5921b1b0b679187481183acbb159e4f8747179ef4513baf435cd2c3153318f1b`
- Checkpoint `output/two-hop-v1/seed-43219/step-00002800.pt`, file SHA `2284a6a14b45…` verified
- Parent `6777c94f…` = prior accepted `5093732c…` (category relations); lineage verified
- Qualification `passed: true`; status `accepted_development`

## What was achieved
- **Genuine two-hop reasoning.** The model combines two facts (`A is a young B; B is a C ⇒
  A is a C`) on unseen nonce entities, with yes-recall 0.99–1.0 AND no-recall 1.0 — unlike the
  earlier rejection-heavy probe (yes-recall 0.18–0.45). This is positive transitive inference,
  not just rejecting false claims.
- **Chain tracking, not shortcut.** The broken-chain exam (second fact about a different parent
  ⇒ answer no) went from 0.565 at the 100-step smoke (before broken-chain training was added) to
  0.975–1.0. The model learned that the second fact must be about the same parent.
- **Held-out phrasing generalization** 0.944–0.994 on unseen chain templates.
- **No forgetting:** category 0.988–1.0, agent/patient/twofact/facts 1.0, abstain 0.992–1.0.

## Honest scope
- Bounded in-lineage lesson; owner-authorized self-review (not independent confirmation).
- Still output-vocabulary-bound for arbitrary *unseen answer tokens* (separate architectural
  ceiling, unchanged by this lesson).
- No architecture change, scaling, image pathway, or gate widening.

## Verification
- Full local suite `pytest -q`: **319 passed**. No hosted CI claimed.
- Colab handoff refreshed to `5921b1b0…`: `colab/mentra-final.pt`, `settings.json` (file sha
  `2284a6a1…`, stable digest `467141b0…`), `RESULT.md`; `run_mentra.py` verified OK locally.
- Unrelated pre-existing dirty files left untouched.
