# Causal availability probe (2026-11-21) — CONFOUNDED, conclusion unsupported

> ## ⚠️ AGENT REVIEW NOTE (2026-11-21)
>
> The 7-agent bug hunt found this causal probe **CONFOUNDED**; its conclusion —
> "coordination failure, not late readout" (§Interpretation below) — is
> **UNSUPPORTED**. Do **not** use it to rule out a readout / late-decode mechanism.
> Two confounds: (1) the injected "correct token embedding" lies along the
> **tied-head shared embedding direction**, so any top-1 change conflates readout
> alignment with head-embedding geometry; (2) **position-alignment inconsistencies
> across scripts** (the "The " vs "The" tokenization / answer-index choice that
> §Method says was "fixed earlier") make the injection position unreliable across
> the experiments being compared. The raw numbers below are preserved verbatim but
> are **unreliable** and must not be cited as evidence for or against a readout
> mechanism. See `docs/engineering/BUG_HUNT_2026_11_21.md` §5.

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

This **qualifies but does not invalidate** the readout-alignment auxiliary loss.
The aux loss is applied at answer positions with gradients flowing through ALL
layers, so it does not merely nudge the final state at inference — it can teach
the network to route the located source identity INTO the answer-position state
during training. The causal probe only shows a *late inference-time injection*
cannot fix it; it does not show the network cannot learn the routing. So the
experiment remains a valid test: if it raises unseen-noun role to ≥95%, the learned
mechanism is "availability routing," not "late readout correction."

If it fails, the causal evidence says the next intervention belongs at the
coordination layer (propagate the attended source identity into the answer state),
not another final-layer tweak. This is exactly research direction 8 (separate
retrieval vs learning availability) and direction 2 (contextual coordination)
from the conceptual model.

## Governance
No weight change from these probes. The readout-alignment experiment continues
under its fixed gates; its result will be judged on measured accuracy, not on
this hypothesis. If it fails, the next justified intervention is at the
coordination layer (get the located source identity INTO the answer-position
residual stream), not another late readout tweak. Negative probe preserved.
