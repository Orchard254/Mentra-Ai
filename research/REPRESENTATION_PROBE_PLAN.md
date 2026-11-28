# Preregistered read-only representation diagnostic on accepted `c91a3c2d…` (2026-11-27)

**Status:** preregistered before execution. No training, promotion, architecture or checkpoint change.
This replaces the closed activation-swap line with a semantically valid, receipt-verified diagnostic.

## Question

Does the accepted student's hidden state at the subject position of a trained category passage
encode that subject's superfamily, in a form that generalizes to **subjects held out from the
probe's training set**?

## Data

Receipt-verified category-lesson TRAIN rows (generator seed 27182), parsed into a passage of the
form `<subject> is a <category>.`, with the label defined as `SUPERFAMILY[category]` giving three
real classes (`animal`/`plant`/`artifact`). One row per passage. Subjects are split into disjoint
train/test pools with a fixed seed; every test subject is absent from probe training.

The category label appears *after* the subject in a causally masked Transformer, so at the subject
token the superfamily cannot be read from future tokens. This is the control against trivial label
readout; the positive control below verifies the probe can read subject identity at that position.

## Method (as actually executed; see Amendment 1)

- Capture the complete residual-stream output of block L (L0–L3) at the queried subject's **second
  occurrence**, in the question after the passage has been processed, via a forward hook under
  `@torch.no_grad()` with the accepted checkpoint loaded by expected SHA. The original plan to
  capture the first passage token is **superseded** by Amendment 1; it could not receive the later
  category information under causal masking.
- Fit a fixed-alpha ridge probe from hidden states to superfamily on train subjects; evaluate on
  held-out subjects. Report accuracy and per-class **recall** (fraction of true class members
  predicted correctly); an earlier implementation computed precision and is preserved as history.
- **Positive control** (instrument validity): identity probe on a row-random split over the SAME
  subjects; must reach ≥0.90 at some layer. This proves the hooks and probe can read information.
- **Negative control** (chance): identical pipeline with shuffled superfamily labels; the gate uses
  the measured held-out majority-class baseline (not an assumed 1/3), which was 0.3874 in the
  executed run.
- Ten held-out test prompts, the full train/test subject lists, the label permutation, the checkpoint
  file SHA and the probe source SHA are recorded in the result.

## Protocol-change record (before first execution)

The question was originally framed around three-hop passages. Before any run, the data source was
changed to `category_relation_lesson` TRAIN rows because all 900 receipt-verified three-hop `yes`
rows carry the single superfamily `animal`, which cannot support a three-class probe or a meaningful
shuffle control. This is a change of **stimulus type**, not just of implementation: the result tests
category-context information at a query-side subject position, not a three-hop chain computation.

## Amendment 1 — measurement position and leakage fixes (2026-11-28, before execution)

The first run was `INSTRUMENT_INVALID` (identity 0.8538–0.8793 < 0.90) and its first-subject-token
capture could not receive the later category information under causal masking. Before any rerun:
- Capture the hidden state at the queried subject's **second occurrence**, in the question after the
  complete passage has been processed. The queried category still follows the subject, so a future
  token is not read, but the passage is now in the representation's receptive field.
- Deduplicate the yes/no category pairs by passage, keeping only the verified `yes` row, so no
  identical passage appears in both probe train and test partitions.
- Downsample all three superfamily classes to equal size; split by subject as before. Balancing
  equalises the pool, but a subject-disjoint held-out subset can still be imbalanced, so the chance
  baseline is **measured from the held-out labels** (it was 0.3874), not assumed to be 1/3.

All scientific gates and interpretation rules are unchanged.

## Fixed gates (declared before running)

- Identity ≥0.90 at some layer and shuffle ≤ min(0.40, majority_baseline + 0.05) at every layer
  are required; otherwise the run is `INSTRUMENT_INVALID` and no representation conclusion is
  drawn. `majority_baseline` is the largest class share among held-out examples — the correct
  chance level for these imbalanced three-class labels, recorded in the result.
- Relation accuracy > max(baseline, shuffle) + 0.10 on held-out subjects → `RELATION_CODE_DETECTED`.
- Relation accuracy ≤ max(baseline, shuffle) + 0.05 → `NO_GENERALIZING_RELATION_CODE`.
- Between → `INCONCLUSIVE`. This recalibration is recorded before execution; no threshold is widened
  after the run.

## Interpretation rule

A detected code establishes linear decodability of superfamily at that layer under this probe; it is
not proof of a dedicated circuit or of causal use at inference. A negative establishes only that this
linear probe on held-out subjects found no such code. No learning capability is claimed either way.

No training, promotion, checkpoint or threshold change is authorized.
