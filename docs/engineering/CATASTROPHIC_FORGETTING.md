# Catastrophic forgetting in Mentra — mechanism and planned fix

## What is missing from our understanding

We have measured *that* skills decay when dropped from rehearsal, but not
**where a skill lives** or **why near-zero gradient interference still produces
forgetting**. These are the open questions this document attacks.

## Architecture-specific mechanism

Mentra is a ~2M-parameter tied-embedding transformer. The head that produces
output tokens **is** the input embedding matrix (`head.weight = token_embedding.weight`).
Consequences:

1. Every update to the embedding changes both input encoding and output decoding.
   A new lesson therefore shifts the coordinate system that every old skill reads
   through — it cannot leave old skills literally untouched.
2. There is no spare capacity: ~15 skills share ~2M parameters. Skills must
   occupy overlapping, distributed patterns; there are no reserved modules.
3. Measured gradient interference is ~0.04 (near zero), yet forgetting happens.
   Two candidate explanations, not yet separated:
   - **drift accumulation**: thousands of near-orthogonal updates displace
     weights far from the old skill's basin;
   - **curvature**: directions orthogonal at one point align after the model moves.

Either way, the practical consequence is the same: **rehearsal does not re-teach
a skill, it anchors the shared solution in place.** That reframes what rehearsal
data should be.

## The key generalization: uncertainty applies to retention too

We already use the student's own wrong answers to *select lessons*
(`UNCERTAINTY_GUIDED_REPAIR.md`). The same signal can select **rehearsal**:

- An example with low log-probability of its correct answer is one where the
  current function is fragile — closest to being forgotten.
- Rehearsing those examples anchors the function exactly where it is weakest.
  This is the same principle as support vectors, boosting hard examples, and
  prioritized experience replay.

`scripts/rehearsal_selector.py` implements this read-only. Smoke test on 400
candidate rows: selected mean log-prob −14.6 vs pool mean −8.3, confirming it
picks genuinely fragile examples.

## Why this makes CPU training faster

Current lessons replay thousands of rows per skill (~10–15k total). If ~40
uncertainty-selected anchors per skill preserve the same function, each lesson
needs an order of magnitude less data and far less compute, while *improving*
retention by focusing replay where it matters. This is a data-selection change,
not an architecture change.

## Validation experiment (pre-registered, not started)

| Question | Test |
|---|---|
| Do uncertainty anchors preserve old skills? | Train a new lesson with (a) full rehearsal and (b) equal-size uncertainty-selected anchors. Compare all old-skill exams. |
| Is the mechanism really uncertainty? | Third arm with equal-size *random* rehearsal; if anchors beat random, selection — not volume — is the cause. |
| Does it help CPU? | Compare wall-clock time and step count. |
| Does forgetting mechanism matter? | Re-measure gradient interference and per-skill activation drift before/after. |

Gates: new-skill exams ≥95%, every old-skill exam ≥95%, retention inside +0.40,
termination 1.0, exact parent lineage. No parameter is added or reshaped.

## Decision rules

- If anchors match full rehearsal at a fraction of the data: adopt as the default
  rehearsal policy for all lessons; this is the concrete "learn faster on CPU"
  improvement.
- If anchors beat full rehearsal: the mechanism is confirmed; investigate whether
  the selected examples also accelerate new-skill learning (contrastive effect).
- If anchors underperform: record the negative; the fragile-example hypothesis is
  wrong for retention, and rehearsal must stay broad. Do not widen gates.

## Relation to the other open problem

Uncertainty-selected rehearsal and frequency-crossed minimal pairs attack the two
halves of the same objective: **retain** old capabilities by anchoring fragile
regions, and **generalize** to new words by removing the output prior with
contrastive pairs. Both are curriculum/data-design changes; neither adds
parameters, image pathways, or reserved modules.
