# Pre-registered: auxiliary subject→chain binding objective (2026-11-26)

Status: **adjudicated 2026-11-26 — FALSIFIED (0/3 correct seeds pass; correct arm loses to the
random-label control); line closed, no promotion.** Selected by `BINDING_CAPACITY_RESULT.md`: the base cannot fit even 16 fixed binding
rows (0.5 train / 0.5 fresh), so ordinary next-token CE on this format does not create the
representation. This changes **how the student learns**, not its size or inference architecture.

## Hypothesis
If the model is additionally supervised to retrieve a subject's own superfamily from the passage
when prompted directly with that subject, the subject-to-chain binding relation will be encoded in
the weights. At inference the ordinary `sample()` path is used — no added module, no cue at
inference, no hardcoded answer. This is a training-policy change with a falsifiable target.

## Design (smallest change supported)
- Add an auxiliary loss ONLY for explicit opt-in research runs. For each binding row, build a
  separate masked example: the passage plus `Subject: <subject>\nChain: <family>`. Only the
  superfamily answer tokens and its end marker are supervised; the prompt and passage are masked.
- The target is a multi-token span, supervised at its own answer positions by ordinary
  masked next-token CE. It is not imposed on arbitrary question positions.
- Loss = main next-token CE + λ · auxiliary CE; λ pre-registered (start 0.5). No new parameters —
  the auxiliary head is the existing tied output embedding.
- Exact same data as the counterbalanced binding lesson (fresh subjects/labels, block/interleaved,
  all four queries, balanced positions), full rehearsal + 3000 abstain rows, frozen exam seed.
- Parent accepted `c91a3c2d…`; no promotion; 3 seeds, ≥2/3 gate.

## Why this could work where data/readout/tether failed
The ordinary yes/no answer can be guessed from recency or prior. A direct subject-to-chain retrieval
prompt cannot be answered without selecting the correct fact chain for the named subject. The
frozen-feature probe showed subject identity is decodable (1.000), so this supervision targets the
missing relation rather than subject identity.
Chemistry analogy (idea generator only): place the two reactants in the same local frame by
supervising their bond explicitly, rather than hoping bulk exposure produces it.

## FIXED gates (unchanged bars)
- Correct binding accuracy ≥0.90 on unseen subjects/labels/phrasings.
- Yes recall ≥0.95 and no recall ≥0.95.
- Each condition (arrangement, chain order, question position) ≥0.90.
- Sanity accuracy ≥0.95.
- Sealed exam ≥0.95.
- All prior retention ≥0.95.
- Parent letter loss increase Δ ≤+0.40.
- ≥2/3 seeds pass. One decisive failure stops the line. No promotion.
These bars must match the executable evaluator exactly; no new gates or relaxations.

## Target tokenization check
Superfamily labels encode to multiple tokens (observed 4-6 tokens). The masked auxiliary answer
supervises each token at its generated answer position, never at an arbitrary question position.

## Exam vocabulary isolation
Training seeds are `27182, 314159, 271831`. Held-out, sealed and sanity vocabularies use separate
fixed seeds `99001, 99991, 424242`. Every training vocabulary excludes every exam vocabulary
string; an executable assertion fails on any overlap.

## Prior-retention coverage
The evaluator must measure every accepted prior skill in the `c91a3c2d…` lineage: twohop,
category, threehop, threehop-broken, patient, abstain, twofact, agent and facts. Each exam must
reach ≥0.95; missing or unlisted coverage fails closed. Letter retention is additionally measured
by loss increase Δ ≤+0.40.

## Control separating mechanism from volume
Run one matched arm with the SAME auxiliary loss but on randomly relabelled binding rows. The final
adjudication must evaluate both arms and report paired per-seed and mean held accuracy. Relationship
supervision is supported only if the correct arm wins on at least two of three seeds and has higher
mean held accuracy than the control.

## Governance
This modifies the training objective — a training-policy change, not a new top-level source module.
Implement additively in an owned training file with focused tests; do not alter canonical default
lessons. No gate widening, no promotion, `c91a3c2d…` frozen. First implement + static checks, then
request a bounded run.
