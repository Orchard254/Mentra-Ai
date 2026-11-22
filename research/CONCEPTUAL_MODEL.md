# Mentra research conceptual model (owner synthesis, 2026-11-21)

The 13 directions are a **research map, not a checklist of modules**. They were
never 13 features to add; they were an attempt to understand how a neural
learner makes representations cooperate, reuses knowledge, learns selectively,
preserves what it knows, and develops new capabilities.

## Progress of the 13 directions (owner's assessment)

| Direction | Status | Evidence |
|---|---|---|
| 1 Distributed representations | Foundation established | Info encoded in hidden states, incl. reps that generalize to unseen nouns |
| 2 Contextual coordination | Partially evidenced | Attention locates source info, but final output can fail to use it |
| 3 Persistent learned knowledge | Operational | Lineage, replay, retention eval, accumulated curriculum |
| 4 Relational learning | Demonstrated within scope | Roles, transformations, construction, controlled fact relations |
| 5 Event representations | Uninvestigated | No explicit event rep validated |
| 6 Higher-order relational abstraction | Unproven | No higher-order transfer exam |
| 7 Selective knowledge reuse | Partial foundation | Rehearsal/reusable skills exist; selective reuse not validated |
| 8 Separate retrieval vs learning availability | Partially diagnosed | Info present but unavailable to readout — concrete example localized |
| 9 Predictive interference control | Tested | Gradient conflict ~0.0402; no mechanism justified |
| 10 Metaplasticity | Unimplemented | No history-adaptive plasticity |
| 11 Representation splitting/recombination | Unimplemented | No evidence justifies it |
| 12 Uncertainty-directed knowledge seeking | Partial | Errors/uncertainty select targeted learning and repair (accepted) |
| 13 Adaptive capacity growth | Unimplemented | No validated growth mechanism |

## The central discovery

**Representation availability and successful use of a representation are
different problems.** Four measured stages:

1. **Information exists** — probe recovers agent identity for unfamiliar nouns
   at 0.82 in layers 1–2.
2. **Attention locates the source** — attention-to-source high and equal for
   success and failure (layer 3: 0.62 vs 0.56).
3. **Readout misaligns** — final hidden state aligns more with a frequent
   alternative than the correct token (`cos(h,e_correct)` 0.168 < 0.241).
4. **Correct info loses at the decision** — produces the familiar alternative
   despite the correct information being accessible earlier in the network.

This turns an architectural intuition into a concrete, measurable failure.

## Cross-mechanism pattern found 2026-11-22 (from the 10 failures)
All failures are NOVEL-OUTPUT-VOCABULARY tests (answer must be an unseen token string);
all successes draw from a small closed trained set. The student is output-vocabulary-bound
(TF 0.95-0.98 vs greedy 0.71-0.86: correct info present, a prior wins the decision). This
unifies the failures — a sharpened statement of the coordination/availability frontier,
not a new achievement. The ONE untried combination: apply the PROVEN error-selected
minimal-pair recipe (what made verification/abstention/retention-repair pass) to byte
emission — prior byte drills were random, never from the student's own errors. Falsifiable
bar before any in-lineage run: scratch stage-1 must beat baseline 0.73 greedy. Details:
research/COORDINATION_DISCRIMINATOR.md cross-mechanism synthesis section.

## How the hypotheses converge

Not 13 isolated mechanisms, but an interdependent model:

- **Representations** — what is encoded?
- **Coordination** — how do representations influence one another in context?
- **Availability** — which information can actually influence the decision?
- **Learning** — how does experience alter representations and their cooperation?
- **Persistence and reuse** — how is knowledge preserved and made useful again?

These stages may operate together, not sequentially. This is a conceptual
research model, not an implemented architecture.

## What is now clearer

- Splitting / event reps / adaptive abstraction are NOT justified by current
  failures — keep as map, do not implement.
- Interference control is not a bottleneck (~0.0402).
- Uncertainty-directed learning is becoming practical (accepted repair loop).
- **Coordination and availability are the live frontier** — the evidence shows
  a mismatch between what Mentra encodes and what it can reliably use.

## The guiding research question

> How can a neural learner dynamically coordinate, access and reuse the
> information its own representations contain, so that the correct information
> wins when needed, without manually teaching every combination?

## Consequence for experiments

The readout-alignment aux loss currently under test is **one intervention**,
not the research answer. It changes the learning method to align the final
state with the tied head, with no new parameters. A complete investigation of
coordination/availability should eventually include at least one *different*
class of intervention so a single mechanism is not mistaken for the cause.
Candidates to pre-register (all keeping the 13 as a map, no module added):
- inference-time retrieval availability (use existing activations without
  rewriting — the architecture assessment's cheapest first test);
- learning availability (gate plasticity of selected projections so a group is
  reused without being rewritten);
- a causal test that distinguishes "information absent from the final state"
  from "information present but not selected by the head".

No reserved domain, expansion or new module is implied. This document records
the owner's framing; it does not by itself change any experiment.
