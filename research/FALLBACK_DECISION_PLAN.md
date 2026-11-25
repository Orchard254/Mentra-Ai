# Pre-registered fallback decision after the complete-recipe run (2026-11-25)

Status: **decision rule fixed before the result exists.** No training, no promotion.

## Trigger
The corrected `--complete` seed-27182 run fails any fixed gate (sealed ≥0.95 + per-class,
held ≥0.90 on unseen phrasings, held-same-form ≥0.90, broken ≥0.90, retention ≥0.95,
letter ≤+0.40). Per `COMPLETE_RECIPE_FRESH_PLAN.md`, data-diversity-only is then falsified.

## How to choose the next intervention (do not guess from the aggregate score)
Re-run the **string-disjoint probe** (`HELD_LABEL_AVAILABILITY_PROBE_PLAN.md`, with its row-split
positive control) on the failed checkpoint, using fresh labels from the same generator. Branches:

- **Branch A — probe still H0** (held ≤ shuffle, control ≈1.0): training did not create a
  label-invariant equality code. Next: a documented **comparison-structure** intervention
  (position-addressed equality readout / contrastive alignment of the two superfamily positions),
  with rationale, fixed gates and explicit governance note before any implementation. Do not run a
  fifth data-only lesson.
- **Branch B — probe H1** (held ≥0.80 and > shuffle): the code now exists but behavior still fails.
  Next: a **decision-path** intervention (readout aligned to the equality direction), not more data.
  The earlier availability result makes this branch unlikely, but measure rather than assume.
- **Branch C — inconclusive** (control also fails): fix the instrument first; do not draw a
  conclusion about the student.

## Cross-domain framing (idea generator, not evidence)
- Pedagogy: trained labels are sight words; fresh strings require decoding the equality rule.
- Chemistry: a catalyst cannot help reactants that never meet — more examples cannot help if the
  comparison never reaches the decision site.
- Biology: the verified readout is a tRNA-like adapter (reads at one position, writes at another);
  if Branch A/B holds, extend that adapter pattern to the equality decision, not to memorized words.
- Physics: lift comes from structure, not power — template count alone cannot fix a missing
  comparison structure.

## Governance
No architecture change without a documented rationale and owner direction. `c91a3c2d…` frozen;
adapter separate; no gate widening; no promotion. One decisive seed stops this line.
