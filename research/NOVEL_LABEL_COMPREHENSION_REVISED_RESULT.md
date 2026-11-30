# Revised one-hop comprehension lesson — FALSIFIED, line closed (2026-11-30)

Preregistration: [`NOVEL_LABEL_COMPREHENSION_LESSON_PLAN.md`](NOVEL_LABEL_COMPREHENSION_LESSON_PLAN.md),
Revised bounded lesson section. Raw output: [`NOVEL_LABEL_COMPREHENSION_REVISED_EVAL_RESULTS.jsonl`](NOVEL_LABEL_COMPREHENSION_REVISED_EVAL_RESULTS.jsonl).
Accepted student unchanged: `c91a3c2d…` (file SHA `9595fb7f…e558c`). No promotion.

## Revisions executed

Expanded broken-chain rehearsal (988 additional unique rows, 31,923–31,939 total rows) and fixed
class weighting (yes 2.0 / no 1.0) on answer-masked CE. Everything else held fixed: parent, tokenizer,
architecture, 3 seeds, 900 steps, exam vocabulary, random-label control, unchanged gates.

## Result

| Seed | Correct held | Control held | Yes / No recall (correct) | Min prior | Pass |
|---|---:|---:|---|---:|---|
| 27182 | 0.6833 | 0.6667 | 0.850 / 0.517 | 0.9667 | FAIL |
| 314159 | 0.7944 | 0.8333 | 0.878 / 0.711 | 0.9667 | FAIL |
| 271831 | 0.6667 | 0.7611 | 0.600 / 0.733 | 0.9500 | FAIL |

Correct mean held **0.7148** vs control mean **0.7537**; correct beat control **1/3** seeds.
**Verdict: `FAIL`, `promotion=NOT_PERMITTED`.**

Retention improved over the first lesson (minimum prior 0.9500, no regression below the bar), so
the rehearsal revision addressed that bottleneck. Held comprehension did not: all seeds stayed far
below 0.90, and the control arm again matched or exceeded the correct arm. Yes/no recall remains
unstable across seeds.

## Stop rule applied

The preregistration states: if the control arm again matches or exceeds the correct arm on held
accuracy, or any prior skill regresses below 0.95, this comprehension line closes. The control arm
exceeded the correct arm on the mean and on two seeds. The line is therefore **closed**, not open
for another tuning round. No gate was widened, no retry run, accepted student intact.

## Meaning for the model roadmap

The unseen-label comprehension row of Model V1 remains unmet. Two bounded teaching changes, each
built from measured bottlenecks, failed with the same control-arm signature. Further tweaks to this
recipe are not evidence-supported. A new V1 idea must target a different learning principle, not
another rehearsal or loss-weight change. No weight edit, no promotion, no architecture change.
