# Learned query projection — RESULT (2026-11-24)

Pre-registered in `LEARNED_QUERY_PROJECTION_PLAN.md`. Small linear projection trained on frozen
base summaries; question → query vector → selects the correct statement window → verified readout
emits the word. Held-out nonce words AND held-out question phrasing (form index 2, unseen in train).
Scratch, `c91a3c2d…` frozen, no promotion.

## Result (corrected run; first run invalidated in LEARNED_QUERY_HARNESS_NOTE.md)
| Seed | exact | held question form | shuffled null | gate |
|---|---:|---:|---:|---|
| 4321 | 1.000 | 1.000 | 0.320 | FAIL (null ≥0.20) |
| 777 | 1.000 | 1.000 | 0.405 | FAIL |
| 999 | 1.000 | 1.000 | 0.375 | FAIL |

## Honest gate reading — do NOT widen post hoc
The pre-registered shuffled-null gate was **<0.20**, but the design has **3 candidate statements**,
so chance = 1/3 ≈ 0.333. Measured nulls 0.32–0.405 are essentially AT CHANCE — which is exactly the
correct behavior for a content-based selector whose signal is destroyed by permutation. The gate was
impossible by construction — an error in MY pre-registration, not a mechanism result.

Per the rules, I do NOT change the gate after seeing the numbers and do NOT claim a clean PASS.
Formal verdict: **fixed gate not met → no commitment.** Scientific note: exact 1.0 and held-form
1.0 with a null at chance is strong positive evidence, but it must be confirmed under a correctly
pre-registered null (chance-based) before any claim.

## Skeptical caveat (Rule 1 — a working idea can still be wrong)
The question contains the category word explicitly ("Which is a mammal?"). The projection could be
learning "extract the category token named in the question and match it to the statement" — a
lexical match, i.e. the literal cue in disguise, not semantic reasoning. Held question FORMS passing
does not rule this out (the category word is still present). Falsifier for next test: a question that
requires INFERENCE without naming the answer attribute — then only a real relation helps.

## What stands / next
Learned-projection selection works in this narrow setup with a valid at-chance null, but the formal
gate was mis-specified and the lexical-shortcut confound is unresolved. No promotion, gate widening,
or lineage change; accepted `c91a3c2d…` frozen. Next: fresh pre-registration with a chance-correct
null and an inference-based question (no answer attribute named). Milestone ≠ goal.
