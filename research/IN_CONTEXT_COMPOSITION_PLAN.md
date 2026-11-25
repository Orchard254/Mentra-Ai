# Pre-registered: in-context relation acquisition + compositional query (2026-11-25, NOT RUN)

Status: **pre-registered design.** Follows two decisive negatives: the learned-query lookup
(`RELATION_VS_LOOKUP_RESULT.md`, held-out 0.23–0.325 ≈ chance) and native-reasoning selection
(`NATIVE_REASONING_PROBE_RESULT.md`, unstated 0.500 vs stated 1.000, yes-recall ~0).

## Why this is genuinely different (Rule 5)
Both failed mechanisms asked the student to pull a relation **out of its own weights**. The evidence
says it cannot: it answers at 1.00 only when the needed fact is **stated in the passage**. Rather
than fight that, use the demonstrated strength as the mechanism:

1. The student **acquires a new relation from the situation** — the passage states relations using
   *labels it has never seen* (novel nonce categories and superfamilies).
2. The question then requires **composing** those newly stated relations with a different subject
   and a different phrasing than any single sentence — not copying one statement.
3. It must ignore distractors and order, and refuse when the needed relation was never stated.

This is knowledge-driven answering from newly learned relationships, tested on labels that cannot
be memorized from the curriculum. No learned selector, no hidden-weight retrieval, no adapter, no
training, no architecture change. It is falsifiable with held-out nonce labels and permutation/null
controls.

## Design (read-only scratch on frozen `c91a3c2d…`)
Passage (two stated facts + a distractor, order permuted):
`blik is a young wren. A wren is in the aerial group. chom is a young thorn. A thorn is in the damp group.`
Query: `Is blik in the aerial group?\n` → `yes.`; `Is blik in the damp group?\n` → `no.`
- **novel labels:** `wren`, `thorn` (categories), `aerial`, `damp` (superfamilies) — none occur in
  the category/three-hop curriculum (which uses mammal/bird/… and animal/plant/artifact).
- **held-out:** a disjoint set of nonce labels per seed; 3 seeds.
- **permutation:** swap fact order; vary distractor position; two query phrasings.
- **null control:** remove the `A wren is in the aerial group.` fact → the correct answer is
  "not answerable"; the student must not still say `yes.`.

## FIXED gates (pre-registered before running)
- compositional accuracy ≥0.95 on ALL 3 seeds, including novel labels and every permutation.
- negative minimal pairs ≥0.95; null control `yes` rate ≤0.38 (chance-with-margin / abstain).
- default inference unchanged; accepted checkpoint file/weights SHA unchanged.
- ALL pass → knowledge-driven answering from newly acquired relations is demonstrated.
- Any fail → record the negative honestly; do **not** widen gates or reframe as success.
- No promotion, no ledger write; `c91a3c2d…` frozen, adapter separate.

## Cost
A few hundred greedy `sample()` calls on CPU — minutes, no training.
