# Pointer v2 design — from cross-domain reasoning (2026-11-24, pre-design, NOT RUN)

Status: **design reasoning only.** Depends on the outcome of the running pointer scratch test.
Accepted student `c91a3c2d…` protected; no architecture/lineage change yet.

## What the first scratch test already shows (partial: seeds 4321=0.0, 777=1.0)
- A pointer readout CAN emit held-out token IDs (seed 777 = 1.0), so the ceiling is not a hard law —
  it is a mechanism/training-stability problem. This is a genuine advance in the diagnosis.
- But it is MIXED across seeds → under the pre-registered bar, inconclusive; no commitment.
- Critical unknown: the run logs no loss, so seed 4321's 0.0 could be (a) failed pointer training,
  (b) inference wiring/argmax failure, or (c) genuine seed-dependent mechanism failure. Do not guess.

## Cross-domain design principles (from CROSS_DOMAIN_REASONING.md)
1. **Math (basis change):** the head is a global fixed basis; the pointer is a per-example frame.
   Failure from a global basis is expected; from a local frame it should be seed-stable if the frame
   is learned properly. A mixed result suggests the frame-learning is unstable, not that the idea is
   wrong.
2. **Chemistry (new orbital):** the readout must be a genuine second pathway, not a patch on the tied
   head. Keep input embedding and output head intact; add a dedicated key/query read.
3. **Biology (duplication + divergence):** duplicate the representation pathway and let the copy
   specialize in addressing; do not re-optimize the original for a second job.
4. **Neuroscience/tRNA (adapter):** the readout should be an adapter that reads a bound token and
   writes it at the answer position — attention over source positions, not a vocabulary argmax.

## Concrete v2 changes (smallest supported by the above)
- **Log training loss and pointer accuracy on BOTH train-pool and held-pool strings every N steps.**
  This resolves the unknown above before any further mechanism change.
- **Separate the two failure modes explicitly:** report train-pool exact (did it learn the copy at
  all?) and held-pool exact (did it generalize?) per seed. The first test only reported held.
- **Stabilize the frame:** average pointer keys over the transformer's last 2 layers (a read drawn
  from more than one representation level — like a bond spanning two orbitals), and use a small
  temperature on the pointer softmax. Keep it a single added pathway, no scaling.
- **Fixed bar stays unchanged:** held exact ≥0.95 on all 3 seeds. Add a diagnostic gate: train-pool
  exact must be ≥0.95 too, so a held failure cannot be mistaken for a failed lesson.

## Decision rule (fixed now)
- ALL 3 seeds pass train-pool AND held-pool ≥0.95 → mechanism is robust; THEN scope a lineage with
  owner direction (material architecture change).
- Otherwise → record the negative, keep `c91a3c2d…`, do not start a lineage. No post-hoc tweaks.

## Cost
~3 × 7 min = ~21 min CPU (scratch, measured ~380 s/seed). Cheap, falsifiable, read-only.
This is the next bounded step; it is NOT yet run.
