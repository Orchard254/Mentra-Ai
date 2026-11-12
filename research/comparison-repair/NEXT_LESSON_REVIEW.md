# Public diagnostic review and proposed next lesson

Reviewed against main f660d5ff684e06419a4b93f9a7e1c299bcfb1dd6.
Read-only diagnostic run: `.venv/bin/python research/comparison-repair/diagnose.py`.
Data seed5819. Three persisted checkpoints were loaded with weights_only=True.
Weight fingerprints were identical before/after every diagnostic run. No optimizer
was constructed and no third training attempt occurred. Results/source in this
folder are PUBLIC adaptive diagnostics, unsuitable for protected promotion.

## Findings

For the original two-symbol candidate on two-symbol public probes (128 per group):
identical127/128 (99.21875%); first-only difference71/128 (55.46875%);
second-only difference84/128 (65.625%); both different120/128 (93.75%).
Probe/training overlap is counted in public-diagnostics.json; novel accuracy is
reported separately. These are descriptive, overlapping local diagnostics, not
fresh independent confirmation. They reinforce a weakness on near-equal strings.

On the single-symbol SAME format, the two-symbol candidate got2/16 identical
pairs and0/16 different pairs correct. The three-symbol candidate got10/16
identical and0/16 different pairs correct. Neither was taught this format.
Consequently these outcomes do NOT isolate conceptual equality from prompt length,
absolute position and output-format generalization. Copying parent's near-zero
SAME scores similarly reflect a wholly untaught operation, not failed copying.

For the three-symbol candidate on three-symbol probes: identical88/128;
first-only69/128; middle-only60/128; last-only76/128; all-different104/128.
These public scores support examining position-wise matching. They do not prove
attention failure, architectural inadequacy, or a specific shortcut mechanism.

## Proposed next bounded teaching sequence (pending independent review)

1. Teach one-character SAME explicitly. Treat exhaustive reproduction on the16
   familiar symbols as a prerequisite diagnostic, not evidence of novel-symbol
   generalization. Include balanced identical/different answers and varied roles.
2. On fixed-length operands, teach a position-specific comparison operation at
   each position; score every position and both answer classes independently.
3. Teach combining position outcomes: strings are equal only if all tested
   positions match. Compare scaffolded teaching against direct SAME under matched
   cumulative steps, examples, replay, model size and time. Experimental controls
   are separate students; the product retains one continuing checkpoint lineage.

Keep operand length and instruction format fixed for the controlled comparison.
Use independent fresh three-symbol operand pools for confirmation, excluding all
operands/prompts used by either prior teaching attempt or these diagnostics, plus
reverse-pair equivalents. All16 one-character self-pairs and all two-character
self-pairs have now been exposed in prior teaching/evaluation, so they cannot be
rebranded as new protected confirmation cases. There remain many unused length-3
strings, but eligibility must be computed from every historical split, not assumed.

Audit per-position symbol frequencies and partner distributions; choose uniformly
among eligible partners instead of taking the first eligible partner. Require
≥95% for both answer classes and each hard-negative subgroup, and prior copying
retention≥95% with no more than5percentage points lost. Preserve the last passing
COPY parent. No architecture change or longer corpus is justified by this review.

This is an implementation-agent review. Independent reviewer qualification and
frozen new confirmation data remain required before the third comparison attempt.
The present diagnostics provide a concrete proposal for that review, not a passed
gate or evidence that the proposed scaffold will work.
