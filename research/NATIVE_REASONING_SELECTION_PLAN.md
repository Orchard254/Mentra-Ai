# Pre-registered: native-reasoning span selection (2026-11-25, NOT RUN)

Status: **pre-registered design.** Follows the decisive failure of the learned-query projection —
held-out categories 0.23–0.325 ≈ chance (`RELATION_VS_LOOKUP_RESULT.md`), i.e. a memorized lookup,
not a reusable relation. This is a genuinely DIFFERENT mechanism, not another projection tweak.

## Why this mechanism (evidence, Rule 5)
- The projection failed because it learned "question word → statement position" (word-level
  association); held-out categories broke it. Raw embeddings failed too (`WORD_EMBED_QUERY_RESULT.md`).
- BUT the accepted student has a genuine, held-out-validated RELATIONAL SKILL: category relations
  on nonce words score 1.00 (`CATEGORY_V3_RESULT.md`), and a surface-independent probe decodes
  C→superfamily at every layer with shuffle control (`REP_PROBE_V2_RESULT.md`).
- So the knowledge EXISTS and generalizes; the selector was the wrong interface. Don't build a
  selector — use the student's own native decision, which already generalizes.

## Design (smallest change, no new training, no new parameters)
For each candidate word in an unmarked passage, ask the ACCEPTED STUDENT its native yes/no question
about the target attribute, using the exact format its accepted lessons generalize on:
- Passage: `w0 is a mammal. w1 is a tree. w2 is a tool.`
- Query (superfamily, never stated in passage): "Which is an animal?"
- For each candidate `wi`, form a closed-set verification in the student's trained format:
  `"The mammal is in the animal group. Is the mammal in the animal group?\n"` — no. Better: ask
  the student to verify the RELATION for the candidate using its own fact format:
  `"{wi} is a mammal. A mammal is an animal. Is {wi} an animal?\n"` → native yes/no (accepts
  known labels), scored by `sample()` on the unmodified model.
- Choose the candidate whose native answer is `yes.`. Emit that word's token IDs through the
  already-verified readout adapter (`READOUT_ADAPTER_RESULT.md`).

This uses NO learned selector: the selection is the student's own native, held-out-generalizing
relational decision. The only added machinery is the verified readout for emission.

## FIXED gates (pre-registered, before running)
- selection accuracy ≥0.95 on ALL 3 seeds, including held-out categories (bird/flower/garment)
  and held-out question forms.
- shuffled passage null ≤0.38 (3-way chance 0.333 + margin); constant-position vs measured base rate.
- emission exact ≥0.95 via verified adapter; default inference unchanged; base SHA unchanged.
- ALL pass → knowledge-driven answering demonstrated by the student's OWN reasoning (a genuine
  advance over the lookup). Fail → record negative, debug. No promotion, no gate widening.

## Cost
Read-only scratch: a few hundred native `sample()` calls + adapter reads, ~minutes CPU.
