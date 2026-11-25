# Pre-registered: held-label availability probe (2026-11-25, NOT RUN)

Status: **pre-registered read-only diagnostic**, no training, no checkpoint change.

## Why (Rule 5 — mechanism before intervention)
Four independent failures now share one shape: on **unfamiliar label strings** the student answers
`no` almost always — learned-query lookup (0.23–0.325), unstated relation (yes-recall ~0),
in-context composition (yes-recall 0.222), and the trained novel-label lesson (held 0.4688, yes-rec
0.008) — while trained labels score 1.000 and all prior skills survive. A fifth run of the same
idea (fresh labels, `FRESH_LABEL_COMPOSITION_PLAN.md`) would repeat the failure unless we first know
*where* it fails. Cross-domain analogy: a catalyst cannot help a reaction whose reactants never
meet; more of the same drilling cannot help if the comparison information never reaches the
decision point.

## Two competing explanations (REASONING_DISCIPLINE §1)
- **H1 availability/prior:** the equality information IS in the hidden state for held labels, but
  the global tied-head decision applies an unfamiliar→`no` prior. (Matches CONCEPTUAL_MODEL's
  "information exists but a learned prior wins at the decision".)
- **H0 representation:** the equality information is NOT encoded for unseen label strings;
  the model has only memorized familiar label→answer pairs.

## Design
- Frozen accepted `c91a3c2d…`, no gradient updates. Rows: held-novel-label balanced yes/no minimal
  pairs (different superfamily strings from `HELD_TRIPLES`), identical passage, only queried group
  changes; also a shuffled-label control.
- Capture last-position hidden activations at every layer via forward hooks (read-only).
- Fit ridge probes on a subset of held superfamily strings; score on a **string-disjoint** held
  subset. 16 label shuffles give the null.
- Also record behavioral accuracy on the exact same rows (expected ≈0.47).

## FIXED interpretation criterion (set before running)
- **H1 supported** iff some layer's real held probe accuracy ≥0.80 AND real > max of 16 shuffles.
  Then the next intervention must target the decision path (not more label drilling).
- **H0 supported** iff all layers' real probe accuracy ≤0.60 (≈shuffle). Then the next intervention
  must teach a comparison representation, e.g. fresh-label-per-step training.
- Mixed/inconclusive → record as such; choose neither; do not force a win.

Checks: per-class recall, shuffle max, layerwise table, exact row IDs. Cost: minutes, CPU only.
No promotion, no gate widening, `c91a3c2d…` frozen.
