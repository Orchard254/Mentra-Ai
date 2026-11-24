# Pre-registered: content-addressed span selection (2026-11-24, NOT RUN)

Status: **design only.** Accepted `c91a3c2d…` protected; scratch, no checkpoint/ledger change.
Motivation: the adapter (`READOUT_ADAPTER_RESULT.md`) copies a MARKED 6-token span at fixed
positions. The goal requires reading an unfamiliar word from an UNMARKED passage. Milestone ≠ goal.

## Hypothesis (from the v3 debug, Rule 5 reasoning)
v3 content-addressed keys failed because held MERGE-token ids (e.g. 1200+) had UNTRAINED embeddings.
Real novel words encode to BYTE tokens (ids 4–259), which WERE trained as inputs in the accepted
student. Therefore content-addressed selection over a real passage may generalize where it failed
for artificial held merge IDs. Falsify this cheaply before any integration change.

## Task
Passage: a sequence of distinct nonce words (byte-token encodings), one of which a cue names by its
surface form. The readout must find the START position of that word in the passage (content-addressed
pointer over all passage positions), then read its token IDs by the validated position mechanism.
Held: full words disjoint from training words; constant-position and shuffled-cue controls.

## Mechanism (smallest change)
- Keep the frozen accepted base; compute hidden states over the passage once.
- START pointer: query = cue hidden state; keys = content hidden states at passage token positions;
  softmax → predicted start position; read LEN tokens from there via the validated position read.
- No new parameters beyond a small start-pointer projection; base still frozen → zero forgetting.

## FIXED gates (pre-registered)
- held-word exact ≥0.95 on ALL 3 seeds; per-token ≥0.95; constant-position control <0.20.
- shuffled-cue control <0.20.
- ALL pass → span selection works on real byte tokens; design an unmarked natural-language version.
- Fail → record negative; the adapter remains a marked-span capability only. No gate widening.

## Cost
~3 × 2 min = ~6 min CPU scratch, read-only. Negatives preserved.
