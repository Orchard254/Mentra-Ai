# Corrected causal-use test — no validated intervention (2026-11-29)

Preregistration: [`WEIGHT_SPACE_PROGRAMMING_PLAN.md`](WEIGHT_SPACE_PROGRAMMING_PLAN.md),
Corrected causal-use test. Raw artifact: [`WEIGHT_SPACE_CAUSAL_USE_V2_EVAL_RESULTS.json`](WEIGHT_SPACE_CAUSAL_USE_V2_EVAL_RESULTS.json).
Immutable run: `output/weight-space-causal-use-v2/20261129T024134Z-313e7fa3acdd/result.json`.
Read-only; `c91a3c2d…` unchanged (file SHA `9595fb7f88a79612…`).

## Result

Twelve candidates were evaluated (layers 0–3 × positions subject/category/last) on 16 validation
pairs each. **Every candidate had 0 eligible pairs**: the pre-patch yes/no logit difference was
already positive in all target prompts. Eligibility was preregistered as `before ≤ 0`, so no flip
rate could be computed and no candidate could meet the ≥0.90 positive-control gate.

`chosen=null`, all four final gates false, **verdict `NO_VALIDATED_INTERVENTION`**. Mean logit
deltas ranged from -0.685 to +1.945 across candidates, but without eligible pairs these cannot be
interpreted as causal use.

## Interpretation

The eligibility measure does not line up with the model's generated answers: the same F1 prompts
produced perfect `no`-recall in the behavioral exam, yet the final-token logit difference was
already positive. A logit-gap criterion is therefore not a valid stand-in for "the model currently
answers no" in this setup.

This is an instrument failure, not evidence about the decodable signal. The intervention was never
validated, so no causal claim is made.

## Consequence and required decision

The preregistration states that if no position validates, the weight-space line stops and an owner
decision on research direction is required. That condition is met. No weight edit, no training, no
promotion occurred; accepted `c91a3c2d…` remains frozen. Any continuation needs a new preregistered
design whose eligibility measure is tied to the model's actual generated answer, not a raw logit gap.
