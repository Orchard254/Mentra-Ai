# Negative-fact passage check — pre-registered

Status: **planned, not started**. Written before any candidate is trained.

## Goal

Next step in the passage-comprehension objective. The accepted student answers
questions about facts that *are* stated in a two-sentence passage. This lesson
tests the stronger claim that it uses the passage as evidence: given a candidate
fact, decide whether that fact is stated in the passage.

- "water is used for cleaning. tree helps with building. Is water used for building? no."
- "water is used for cleaning. tree helps with building. Is tree used for building? yes."

The negative case uses a subject from one clause with the purpose from the other,
so word matching alone gives the wrong answer. Both truth values and both answer
forms are balanced.

## Acceptance criteria (fixed before training)

| Check | Bar |
|---|---:|
| Yes/no fact verification on unseen passages and unseen candidate pairs | >= 95% exact match |
| Passages, facts, construction, paragraph, transformations, word classes, roles, greetings, cue-free | each >= 95% |
| G1 / G2 / G3 / G4 | each >= 95% |
| Retention | inside +0.40 (pathway scope) |
| Native update, full budget, exact parent lineage | required |

## Method constraints

- Start from the accepted parent (`V2/comprehension/passages`, `3b4c1070…`) read
  from the ledger, never hardcoded.
- Same architecture, frozen 4096-ID tokenizer, no larger or external model.
- Deterministic local labels, no teacher model, no exam data in gradients.
- Two facts per passage with **different templates** (the fix that removed
  ambiguous binding in the last lesson); disjoint train/held-out combinations;
  exact taught vocabulary (inflection/capitalisation changes remain out of scope).
- Rehearse all accepted skills plus early letter rows. Fresh AdamW; steps and LR
  written to `plan.json` before the run.
- Isolated output directory; failed candidates are rejected and recorded.

## Honest scope

Verifying a stated fact within a short provided passage — not open-world truth
checking, contradiction reasoning across documents, or knowledge revision from
new evidence. Those remain deferred research themes.
