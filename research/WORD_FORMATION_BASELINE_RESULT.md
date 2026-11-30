# Word-formation baseline — measured starting point (2026-11-30)

Preregistration: [`PRODUCTIVE_WORD_FORMATION_PLAN.md`](PRODUCTIVE_WORD_FORMATION_PLAN.md).
Raw result: [`WORD_FORMATION_BASELINE_EVAL_RESULTS.json`](WORD_FORMATION_BASELINE_EVAL_RESULTS.json).
Immutable run: `output/word-formation-baseline/20261130T085905Z-eb634871f083/result.json`.
Read-only; `c91a3c2d…` unchanged (file SHA `9595fb7f88a79612…`).

## Result

| Split | Comprehension | Generation |
|---|---:|---:|
| Train | 0.4240 | 0.0000 |
| Development | 0.4315 | 0.0000 |
| Sealed | 0.4040 | 0.0000 |

Comprehension is near chance: the student has no word-formation skill yet. Generation is 0.000 on
every split, including training rows where `teacher.` is the expected answer, confirming the
emission ceiling before any lesson.

## Consequence

This is the measured pre-training baseline. It is not a failure of the dataset; it is the expected
starting point. The next bounded step is one preregistered training lesson with direct generation
targets and unchanged gates. No training has been run by this step.
