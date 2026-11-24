# Pointer v4 design — position-addressed readout (2026-11-24, NOT RUN)

Status: **design only.** Accepted student `c91a3c2d…` protected; scratch, no lineage/ledger change.

## Why this design (debug chain, Rules 1/3/5/6)
- v1 mixed [0,1,0] → emission of held IDs is POSSIBLE (machine has no limit).
- v2 one-pass read removed exposure bias but train 1.0 / held 0 → memorized fixed strings.
- v3 split by token, fresh strings → train 1.0 / held 0 → content keys shift: keys came from hidden
  states containing UNTRAINED held-token embeddings. Each failure had a reason; each reason was a
  design fault, not a machine limit. Now choose the correct design, not a patch.

## Cross-domain principle
A readout that must work on unseen tokens cannot depend on those tokens' learned embeddings.
- Chemistry: a catalyst works by STRUCTURE, independent of which molecule it meets.
- Biology: tRNA recognizes a codon by structure, not by memorized identity.
- Math: learn `read(i)` equivariant to token identity — the ADDRESS (position) is the coordinate.

## Design (smallest change that removes the cause)
- **KEY = learned POSITION embedding** of source positions 2..7 — NOT content hidden states.
  No dependence on token embeddings whatsoever, so untrained held IDs cannot cause a shift.
- **QUERY = learned step coordinate** added to a prompt summary (SEP position hidden state, which
  contains no source-token content because of causal masking).
- Score = `wq(query) · wk(pos_emb(j)) / sqrt(d)`, softmax over j in 2..7.
- Read the token at the selected position from the prompt. Generation still one-pass.
- Log loss, train-token and held-token exact every 500 steps; constant-position control.

## FIXED bar (pre-registered)
- train-token exact ≥0.95 AND held-token exact ≥0.95 on ALL 3 seeds; control < 0.20.
- ALL pass → robust mechanism; scope a lineage decision with owner direction (not start one).
- Otherwise → record negative, keep `c91a3c2d…`, no lineage. No post-hoc tweaks.

## Cost
~3 × 4 min = ~12 min CPU scratch, read-only. Negatives preserved.
