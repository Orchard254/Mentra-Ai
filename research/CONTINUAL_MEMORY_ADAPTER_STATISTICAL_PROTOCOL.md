# Continual-memory adapter — statistical protocol for the next local run

**Status:** owner-authorized protocol lock, 3 December 2026. Written before execution of the compositional harness or five-seed comparison.

## Research claim and comparison

The primary architectural comparison is stable-adaptive versus the capacity-matched shared-small condition. Shared is a full-model reference; shared-replay is the practical rehearsal benchmark. Stable-adaptive is not required to beat replay on every endpoint.

The primary claim is conjunctive: the adaptive condition must improve both held-out transfer and cross-skill composition by a meaningful amount. These are the **only two co-primary endpoints**:

1. Transfer: paired seed-level accuracy difference, stable-adaptive minus shared-small.
2. Composition: paired seed-level accuracy difference, stable-adaptive minus shared-small.

Each must exceed the absolute meaningful-effect threshold (MME) of **+0.10**. Standardized effect size such as Cohen's d-z is descriptive and does not replace this absolute threshold.

## Multiplicity and uncertainty

The family is fixed to transfer and composition, family size 2, at family-wise alpha 0.05.

- Compute both raw paired normal-approximation p-values from the five paired seed differences.
- Apply Holm's step-down procedure once to the complete two-p-value family. Adjusted p-values and declarations that Holm was applied are never caller inputs.
- Compute Bonferroni simultaneous two-sided confidence intervals from the same two endpoints, using per-endpoint alpha 0.05/2. This is deliberately conservative and provides family-wise interval coverage; it is not described as a Holm confidence interval.
- Each endpoint's five differences are keyed by the same five integer seed IDs. The family builder rejects missing or mismatched seed sets, and classification recomputes statistics from the retained keyed differences.
- The normal approximation is disclosed; it is not an exact Student's t procedure. Five seeds remain exploratory, not confirmatory.

## Classification

SUPPORTS-EXPLORATORY requires both co-primary adjusted p-values to pass alpha, both simultaneous interval lower bounds to exceed +0.10, and every prespecified retention, acquisition, leakage, negative-control and compute-only guardrail to pass.

A significant negative effect on either co-primary endpoint, or a failed leakage/negative-control validity condition, is FALSIFIES. An interval upper bound below +0.10 on either endpoint is WEAKENS. All remaining cases are UNDERPOWERED-INCONCLUSIVE. Nonsignificance alone is not evidence of no effect; post-hoc achieved power is not a classification gate.

## Separate outcomes and guardrails

Retention and acquisition remain distinct guardrails; they are not substituted for transfer or composition and are not included in this co-primary family. Unknown/unfamiliar rejection and false-reject outcomes remain separately reported safety/secondary outcomes. They cannot be used to claim the primary architectural hypothesis. Any future claim that makes one of those outcomes co-primary requires a protocol revision before its outcome data are examined, with the full revised family included in the adjustment.

Existing guardrail targets remain: retention non-inferiority margin 0.02, acquisition non-inferiority margin 0.02, and unfamiliar false-acceptance reduction target 0.10 without worsening false rejection. The current pure harness only receives retention/acquisition pass flags; it does not calculate these guardrails from raw results. Local reports must retain underlying endpoint measurements and show how each flag was determined.

## Execution boundary

This document and the harness are protocol/implementation work only. No data are generated, no training or experiment is run, no sealed examination is accessed, and no accepted checkpoint, tokenizer, ledger, curriculum or source registry is changed. The next local run must use the five fixed paired seeds and the same data, budget and comparison definitions across conditions.

## Retention and acquisition guardrail calculation

The retention and acquisition non-inferiority decisions are derived from raw paired seed-level loss changes, not caller-supplied booleans. For each seed, calculate (stable-adaptive loss after minus before) minus (shared-small loss after minus before). Use retention-stage development loss for retention and new-stage development loss for acquisition. Negative values favour stable-adaptive. Both endpoint maps must contain the same five seed IDs as transfer and composition. The fixed margin is +0.02 loss units. Calculate simultaneous two-sided normal-approximation intervals with Bonferroni alpha 0.05/2 across these two guardrails. Non-inferiority passes only when each upper interval bound is at or below +0.02. A guardrail establishes worsening only when its lower bound exceeds +0.02; other non-passing cases are inconclusive. These are exploratory five-seed intervals, not confirmatory evidence. The current training runner does not yet produce this paired multi-seed evidence; do not fabricate inputs or run it as the planned experiment until integration is implemented.
