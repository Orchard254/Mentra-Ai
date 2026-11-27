# Preregistered read-only representation diagnostic on accepted `c91a3c2d…` (2026-11-27)

**Status:** preregistered before execution. No training, promotion, architecture or checkpoint change.
This replaces the closed activation-swap line with a semantically valid, receipt-verified diagnostic.

## Question

Does the accepted student's hidden state encode a subject's superfamily at the end of a three-hop
passage, in a form that generalizes to **subjects held out from the probe's training set**?

## Data

Receipt-verified three-hop TRAIN rows (generator seed 27182), parsed into passage, subject `a` and
true superfamily `s` (`animal`/`plant`/`artifact`). One row per passage. Subjects are split into
disjoint train/test pools with a fixed seed; every test subject is absent from probe training.
Prompts are passage-only (no question text), so labels are not visible in the input.

## Method

- Capture the complete residual-stream output of block L (L0–L3) at the final passage token via a
  forward hook, under `@torch.no_grad()` with the accepted checkpoint loaded by expected SHA.
- Fit a fixed-alpha ridge probe from hidden states to superfamily on train subjects; evaluate on
  held-out subjects. Report accuracy and per-class recall.
- **Positive control** (instrument validity): identity probe on a row-random split over the SAME
  subjects; must reach ≥0.90 at some layer. This proves the hooks and probe can read information.
- **Negative control** (chance): identical pipeline with shuffled superfamily labels; must be
  ≤0.40 (near the 3-class chance level).
- All prompts, train/test subject lists and label permutations are recorded in the result.

## Fixed gates (declared before running)

- Identity ≥0.90 at some layer and shuffle ≤0.40 at every layer are required; otherwise the run is
  `INSTRUMENT_INVALID` and no representation conclusion is drawn.
- Relation probe accuracy > shuffle + 0.10 on held-out subjects → `RELATION_CODE_DETECTED`.
- Relation accuracy ≤ shuffle + 0.05 → `NO_GENERALIZING_RELATION_CODE`.
- Between → `INCONCLUSIVE`. No threshold is widened after the run.

## Interpretation rule

A detected code establishes linear decodability of superfamily at that layer under this probe; it is
not proof of a dedicated circuit or of causal use at inference. A negative establishes only that this
linear probe on held-out subjects found no such code. No learning capability is claimed either way.

No training, promotion, checkpoint or threshold change is authorized.
