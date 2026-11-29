# Causal-use test — does not support use (2026-11-29)

Preregistration: [`WEIGHT_SPACE_PROGRAMMING_PLAN.md`](WEIGHT_SPACE_PROGRAMMING_PLAN.md),
Causal-use test. Raw artifact: [`WEIGHT_SPACE_CAUSAL_USE_EVAL_RESULTS.json`](WEIGHT_SPACE_CAUSAL_USE_EVAL_RESULTS.json).
Immutable run: `output/weight-space-causal-use/20261129T022144Z-386c11c0038c/result.json`.
Read-only; `c91a3c2d…` unchanged (file SHA `9595fb7f88a79612…`).

## Result

Intervention at block L1, final prompt token, 30 same-query/opposite-answer pairs per condition.

| Condition | Flip rate | Mean logit delta |
|---|---:|---:|
| Positive (`mammal → animal` source) | 0.000 | -0.7029 |
| Selected (`reptile → animal` source) | 0.000 | -0.5387 |
| Shuffle | 0.000 | -0.5494 |
| Random mapping | 0.000 | -0.8053 |

Gates: positive ≥0.90 **fail**, selected ≥0.90 **fail**, shuffle ≤0.10 pass, random ≤0.10 pass.
**Verdict: `DOES_NOT_SUPPORT_USE`.**

## Interpretation

No condition flipped the answer, including the positive control that was supposed to show the
intervention can work. Every patch pushed the yes/no logit difference further toward "no", including
the positive source. The result does not support causal use of the decodable signal at this position.

It also fails its own positive control, so this particular patch cannot distinguish "the signal is
not used" from "the intervention does not reach the answer computation". The flip-rate metric did
not record how many targets were eligible to flip (those already answering "no" before the patch),
which is a measurement limitation to correct in any follow-up.

## Consequence

No weight edit, no training, no promotion; accepted student frozen. Earlier results stand: the
mapping is linearly decodable but behaviorally unused at 0.500. A follow-up would need a validated
intervention (working positive control) and a preregistered metric that records pre-intervention
answer state before any causal claim.
