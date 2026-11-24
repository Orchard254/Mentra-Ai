# Pre-registered lesson: three-hop / multi-fact integration (2026-11-24)

Status: **pre-registered, NOT RUN.** Owner granted full autonomous authority (Colab GPU if CPU
is slow). Accepted student = `V2/comprehension/two-hop-chaining` (`5921b1b0…`). Targets the
"multiple related facts / deeper composition" frontier using closed-set answers.

## Evidence informing the design
- `TWO_HOP_V1_RESULT.md`: 2-hop chaining is genuinely solved (3/3 seeds, sealed 0.996–1.0,
  broken-chain 0.975–1.0) using balanced minimal pairs + same-family hard negatives +
  broken-chain training + cover-balanced templates + frozen exam + full rehearsal + 3000 abstain.
  Reuse this exact recipe.
- The smoke-test lesson (sealed reachable by lexical shortcut, broken at chance until broken-chain
  training was added) proves a broken-chain exam/training is essential — include it here too.
- Taxonomy: parent → category → superfamily (animal/plant/artifact) gives a genuine 3-hop chain.

## Task format
Passage: `{a} is a young {b}. The {b} is a {c}. The {c} is in the {s} group.`
Question: `Is {a} in the {s2} group?`
- YES (positive 3-hop chain): s2 = S = superfamily(c) → `yes.`
- NO (hard negative, minimal pair): s2 = a different superfamily → `no.` (identical passage,
  only queried superfamily changes).
- Broken-chain exam: third fact about a DIFFERENT category c2 (≠ c) with its own superfamily S2,
  query S2 → `no.` (tests tracking that the chain's third fact is about c, not an unrelated group).

## Design choices (evidence-backed, same as the successful 2-hop lesson)
1. Balanced minimal pairs (yes on S, no on other superfamily); 3 superfamilies, explicit 50/50.
2. Cover-balanced templates (3 trained phrasings of the third fact; 2 held-out).
3. Disjoint nonce entities; frozen exam seed for all training seeds.
4. Broken-chain training pairs (so the exam isn't shortcut-passable).
5. Full rehearsal + 3000 abstain rows (prevents the v2-style abstention regression).
6. Retention exams include category AND 2-hop (the two just-accepted skills).
7. No architecture/scale/lineage change; continues from `5921b1b0…`.

## FIXED gates (pre-registered, before running)
| Gate | Threshold |
|---|---|
| Three-hop sealed exam (frozen, unseen nonce) | exact ≥ 0.95 AND yes-recall ≥ 0.95 AND no-recall ≥ 0.95 |
| Held-out template exam | exact ≥ 0.90 |
| Broken-chain exam | exact ≥ 0.90 |
| Termination (all exams) | 1.000 |
| Retention: twohop / category / agent / patient / twofact / abstain / facts | each ≥ 0.95 |
| Letter loss delta | ≤ +0.40 |
| Parent weights | == `5921b1b0…` (current accepted) |
| Seed robustness | ≥ 2 of 3 seeds (27182, 16180, 43219) pass ALL gates |

## Decision rule (fixed now)
- ≥2 of 3 pass → promote best passing seed via canonical ledger (re-verify gates from results).
- <2 of 3 pass → keep `5921b1b0…`, record negative, no widening/cherry-picking.

## Cost / execution
~3 × 39 min ≈ 117 min local CPU, or Colab GPU (handoff refreshed to `5921b1b0…`). Cheap
pre-flight + smoke test first. No hosted CI. Accepted student protected; `--no-ledger` until final.
