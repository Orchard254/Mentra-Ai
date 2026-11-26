# Pre-registered: auxiliary subject→chain binding objective (2026-11-26, NOT RUN)

Status: **design**, not implemented, not run. Selected by `BINDING_CAPACITY_RESULT.md`: the base
cannot fit even 16 fixed binding rows (0.5 train / 0.5 fresh), so ordinary next-token CE on this
format does not create the representation. This changes **how the student learns**, not its size or
inference architecture.

## Hypothesis
If, during a lesson, the model is additionally supervised to predict the correct superfamily at the
**query-subject position** from the passage states of that subject's own chain, the binding relation
will be encoded in the weights. At inference the ordinary `sample()` path is used — no added module,
no cue, no hardcoded answer. This is a training-policy change (like the validated lookahead
auxiliary line) with a new, falsifiable target.

## Design (smallest change supported)
- Add an auxiliary loss to the lesson trainer ONLY for explicit opt-in lesson runs:
  for each binding row, starting at the position of the queried subject in the question,
  predict the complete superfamily token span belonging to that subject (from the passage),
  with answer masking. The target span is multi-token; ordinary next-token CE applies.
- Loss = main next-token CE + λ · auxiliary CE; λ pre-registered (start 0.5). No new parameters —
  the auxiliary head is the existing tied output embedding.
- Exact same data as the counterbalanced binding lesson (fresh subjects/labels, block/interleaved,
  all four queries, balanced positions), full rehearsal + 3000 abstain rows, frozen exam seed.
- Parent accepted `c91a3c2d…`; no promotion; 3 seeds, ≥2/3 gate.

## Why this could work where data/readout/tether failed
Next-token CE at the answer position never required the model to represent "which chain belongs to
the subject" — it could answer from recency/prior. Supervising the subject position forces the
information to be present where the probe showed subject identity is already decodable (1.000).
Chemistry analogy (idea generator only): place the two reactants in the same local frame by
supervising their bond explicitly, rather than hoping bulk exposure produces it.

## FIXED gates (unchanged bars)
- Correct binding accuracy ≥0.90 on held-out-like unseen subjects/phrasings, with yes/no recall ≥0.95.
- Condition-level accuracy ≥0.90 across arrangement, chain order, and question position.
- Sanity accuracy ≥0.95 and bounded-run parent letter retention Δ ≤+0.40.
- ≥2/3 of 3 seeds pass. A decisive fail stops the line; the accepted student is not promoted.
These are the pre-registered bars; no new gates or verbal relaxations.

## Target tokenization check
Superfamily labels encode to multiple tokens (observed 4-6 tokens). Therefore the auxiliary
objective must predict a span, not one repeated single-position distribution.

## Control separating mechanism from volume
Run one matched arm with the SAME auxiliary loss but on randomly relabelled binding rows. If the
correct auxiliary arm wins, the supervision target — not extra gradient steps — caused the change.

## Governance
This modifies the training objective — a training-policy change, not a new top-level source module.
Implement additively in an owned training file with focused tests; do not alter canonical default
lessons. No gate widening, no promotion, `c91a3c2d…` frozen. First implement + static checks, then
request a bounded run.
