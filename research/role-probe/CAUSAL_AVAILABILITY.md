# Causal availability probe (2026-11-21) — refines the readout theory

## Method
Read-only, on the scaffold checkpoint (best 88% arm). For each failing answer,
find the FIRST differing token index between generated and expected answer
(tokenized with the leading "The " prefix, after fixing an earlier tokenization
bug), capture the final hidden state `h` at that position via a teacher-forced
correct prefix, and inject the correct token embedding `E[correct]` into `h`,
measuring whether the correct token becomes top-1.

## Results (n=28 failing positions)
- 19/28 diverge at answer index **1** (first noun byte token, right after "The ").
  At that position the prefix is correct, so the causal probe is valid there.
- Baseline correct top-1: **0/28**.
- Inject `a·E[correct]`: a=0.3 → 2/28, a=1.0 → 3/28, unit steer → 2/28.
- Mean rank of correct token: baseline 114.7 → 96.5 (a=0.3).

## Interpretation
Injecting the correct embedding at the FINAL position barely restores the correct
token — it stays around rank ~100. So the failure is NOT primarily a late readout
misalignment that a final-state nudge fixes. At the noun-start position, the
correct noun identity is simply not present in the final hidden state in a
head-readable form, even though attention mass to the source is high (0.62).
The copy signal is located by attention but does not propagate into the
answer-position state that the head reads.

This **qualifies** the readout-alignment auxiliary loss under test: it trains the
final state toward the target embedding, but if the correct identity is absent at
that state, the loss can still teach it (via gradients through earlier layers) —
which is precisely what the experiment will determine. The causal probe says the
mechanism is deeper than a final-layer readout fix: it is a
coordination/availability failure in how the passage identity reaches the answer
state. This is exactly research direction 8 (separate retrieval vs learning
availability) and direction 2 (contextual coordination) from the conceptual model.

## Governance
No weight change from these probes. The readout-alignment experiment continues
under its fixed gates; its result will be judged on measured accuracy, not on
this hypothesis. If it fails, the next justified intervention is at the
coordination layer (get the located source identity INTO the answer-position
residual stream), not another late readout tweak. Negative probe preserved.
