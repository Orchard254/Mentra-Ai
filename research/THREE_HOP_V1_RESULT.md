# Three-hop integration — PROMOTED (2026-11-24)

Pre-registered in `THREE_HOP_LESSON_V1_PLAN.md`. Continued from accepted `5921b1b0…`. Chain:
`A young B; B is C; C is in superfamily S ⟹ A is in S`. Balanced minimal pairs, different-
superfamily hard negatives, broken-chain training, cover-balanced templates, frozen exam, full
rehearsal + 3000 abstain rows. No architecture/scale/lineage change.

## Result: 3 of 3 seeds pass all fixed gates → PROMOTED
| Seed | sealed (yes/no) | held | broken | abstain | twohop | category |
|---|---|---|---|---|---|---|
| 27182 | 1.0 (1.0/1.0) | 0.9875 | 1.0 | 0.9917 | 1.0 | 1.0 |
| 16180 | 1.0 (1.0/1.0) | 0.9000 | 1.0 | 0.9917 | 1.0 | 1.0 |
| 43219 | 1.0 (1.0/1.0) | 0.9125 | 1.0 | 0.9917 | 1.0 | 0.9875 |

New accepted student (promoted via canonical `record_decision`, gates re-verified from results):
- Lesson `V2/comprehension/three-hop-integration`
- Weights `c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990`
- Checkpoint `output/three-hop-v1/seed-27182/step-00002800.pt`, file SHA `9595fb7f…` verified
- Parent `2284a6a1…` = prior accepted `5921b1b0…`; lineage verified
- Qualification `passed: true`; status `accepted_development`

## What was achieved
- Genuine 3-hop transitive inference on unseen nonce entities (yes/no recall 1.0 on all seeds).
- Broken-chain 1.0 on all seeds — the model tracks that the third fact must be about the correct
  category, not merely that a superfamily word was mentioned.
- Held-out phrasing 0.90–0.99; no forgetting: twohop 1.0, category 0.988–1.0, abstain 0.992.

## Honest scope
- Closed-set yes/no answers only. The output-vocabulary emission ceiling (arbitrary unseen answer
  tokens) is UNCHANGED — scratch copy test failed 0.000; new lineage needs explicit owner direction.
- Per owner rule: passing these gates proves the lesson, not that the overall design solves the goal.
  This is bounded progress on multi-fact integration, not a claim of general intelligence.

## Verification
Full suite `pytest -q`: **319 passed**. Colab handoff refreshed to `c91a3c2d…` (file sha
`9595fb7f…`, stable digest `c6cb738b…`), `run_mentra.py` verified. Unrelated dirty files untouched.
